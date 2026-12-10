"""Checks for hotornot.schedule. Run: python tests/schedule_check.py  (no GPU needed)

1. low-rank posterior updates match a direct inverse
2. a judged order is never re-asked; pairs judged both ways are excluded
3. shares: swap and random counts as configured
4. connectivity repair: a bridge gets a second edge, a split graph gets linked,
   unconnected images get topped up
5. end to end with a simulated deterministic judge: adaptive scheduling vs
   uniform random pairs at the same budget, both starting from the same
   connected bootstrap
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotornot.design import random_regular  # noqa: E402
from hotornot.fit import fit  # noqa: E402
from hotornot.graph import bridges, components  # noqa: E402
from hotornot.schedule import (PlanState, SchedulerConfig, _Posterior, judged_pairs,  # noqa: E402
                               plan_batch, state_from_fit)


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0


def check_posterior():
    print("1. low-rank posterior vs direct inverse")
    rng = np.random.default_rng(0)
    n = 30
    Q = rng.normal(size=(n, n))
    prec = Q @ Q.T / n + np.eye(n)
    S = np.linalg.inv(prec)
    post = _Posterior(S, target=rng.normal(size=n))
    for _ in range(12):
        i, j = rng.choice(n, 2, replace=False)
        w = rng.uniform(0.05, 0.25)
        post.update(i, j, w)
        u = np.zeros(n)
        u[i], u[j] = 1, -1
        prec = prec + w * np.outer(u, u)
    S_true = np.linalg.inv(prec)
    errs = []
    for _ in range(50):
        i, j = rng.choice(n, 2, replace=False)
        R_true = S_true[i, i] + S_true[j, j] - 2 * S_true[i, j]
        u = np.zeros(n)
        u[i], u[j] = 1, -1
        errs.append(abs(post.R(i, j) - R_true))
        errs.append(abs(post.cSu(i, j) - post.target @ S_true @ u))
    ok(max(errs) < 1e-9, f"max abs error {max(errs):.1e}")


def toy_state(n=40, judged=(), cell=None, seed=0):
    rng = np.random.default_rng(seed)
    images = [f"p{k:03d}" for k in range(n)]
    return PlanState(images=images, mean=rng.normal(size=n), cov=np.eye(n) * 0.5,
                     judged=set(judged), cell=cell)


def check_no_repeats_and_shares():
    print("2-3. no repeated orders; shares")
    n = 60
    images = [f"p{k:03d}" for k in range(n)]
    rnd = random.Random(1)
    edges = random_regular(n, 4, rnd)
    judged = {(images[i], images[j]) for i, j in edges}
    both = list(judged)[:10]                       # some pairs judged in both orders
    judged |= {(b, a) for a, b in both}
    st = toy_state(n, judged)
    cfg = SchedulerConfig(batch_size=80, random_share=0.15, swap_share=0.10, min_degree=0)
    plan = plan_batch(st, cfg, rng_seed=3)
    asked = [(p.first, p.second) for p in plan.picks]
    ok(not (set(asked) & judged), "no pick repeats a judged order")
    both_keys = {frozenset(x) for x in both}
    ok(not any(frozenset(a) in both_keys for a in asked), "pairs judged both ways are excluded")
    ok(len({frozenset(a) for a in asked}) == len(asked), "no pair twice in a batch")
    ok(len(asked) == 80, f"batch filled: {len(asked)}")
    s = plan.stats
    ok(s["swap"] == 8 and s["random"] == 12, f"swap {s['swap']} (8), random {s['random']} (12), eig {s['eig']}")
    swaps = [p for p in plan.picks if p.source == "swap"]
    ok(all((p.second, p.first) in judged for p in swaps), "every swap reverses a judged pair")


def check_repair():
    print("4. connectivity repair")
    # two 4-regular halves joined by one edge (a bridge), plus 3 unconnected images
    n_half, rnd = 20, random.Random(2)
    a = random_regular(n_half, 4, rnd)
    b = [(i + n_half, j + n_half) for i, j in random_regular(n_half, 4, rnd)]
    edges = a + b + [(0, n_half)]
    n = 2 * n_half + 3
    images = [f"p{k:03d}" for k in range(n)]
    judged = {(images[i], images[j]) for i, j in edges}
    ok(len(bridges(n, edges)) == 1, "setup has exactly one bridge")
    st = toy_state(n, judged)
    plan = plan_batch(st, SchedulerConfig(batch_size=40, min_degree=3), rng_seed=0)
    idx = {p: k for k, p in enumerate(images)}
    new = [(idx[p.first], idx[p.second]) for p in plan.picks]
    forced = [p for p in plan.picks if p.source in ("bridge", "bootstrap")]
    after = edges + new
    ok(not bridges(n, edges + [(idx[p.first], idx[p.second]) for p in forced]),
       f"forced picks remove the bridge ({sum(p.source == 'bridge' for p in forced)} bridge picks)")
    deg = np.bincount(np.array(after).ravel(), minlength=n)
    ok(all(deg[k] >= 3 for k in range(2 * n_half, n)), "unconnected images topped up to degree 3")
    ok(max(components(n, after)) == 0, "graph connected after the batch")
    # split graph: two halves with no link at all
    st2 = toy_state(2 * n_half, {(images[i], images[j]) for i, j in a + b})
    plan2 = plan_batch(st2, SchedulerConfig(batch_size=20), rng_seed=0)
    new2 = [(idx[p.first], idx[p.second]) for p in plan2.picks if p.source == "bridge"]
    ok(max(components(2 * n_half, a + b + new2)) == 0, "split graph linked by forced picks")
    # cells: same-cell pairs preferred
    cell = [k % 4 for k in range(2 * n_half)]
    st3 = toy_state(2 * n_half, {(images[i], images[j]) for i, j in a + b + [(0, n_half)]}, cell=cell)
    plan3 = plan_batch(st3, SchedulerConfig(batch_size=30, random_share=0, swap_share=0), rng_seed=0)
    eig = [p for p in plan3.picks if p.source == "eig"]
    same = np.mean([cell[idx[p.first]] == cell[idx[p.second]] for p in eig])
    ok(same > 0.5, f"with cells, {same:.0%} of eig picks are within-cell (chance 25%)")


# -- 5. simulation ---------------------------------------------------------------------------

class SimJudge:
    """Deterministic, saturating, first-slot-biased judge in logits."""

    def __init__(self, truth, h=0.6, scale=1.5, cap=6.0, noise=1.0, seed=0):
        self.truth, self.h, self.scale, self.cap, self.noise = truth, h, scale, cap, noise
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def __call__(self, a, b):
        if (a, b) not in self.cache:
            z = self.h + self.scale * (self.truth[a] - self.truth[b])
            d = self.cap * np.tanh(z / self.cap) + self.rng.normal(0, self.noise)
            self.cache[(a, b)] = d
        return self.cache[(a, b)]


def rows(pairs, judge, source):
    out = []
    for a, b in pairs:
        d = judge(a, b)
        out.append({"photo_first": a, "photo_second": b, "folio_first": a, "folio_second": b,
                    "prompt_id": "t.v1", "logit_a": 20 + d / 2, "logit_b": 20 - d / 2, "source": source})
    return out


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def simulate(n=300, k=8, batch=150, seed=0, adaptive=True):
    rng = np.random.default_rng(seed)
    images = [f"img{t:04d}" for t in range(n)]
    truth = dict(zip(images, rng.normal(0, 1, n)))
    judge = SimJudge(truth, seed=seed)
    rnd = random.Random(seed)
    boot = [(images[i], images[j]) if rnd.random() < 0.5 else (images[j], images[i])
            for i, j in random_regular(n, 3, rnd)]
    c = pd.DataFrame(rows(boot, judge, "bootstrap"))
    budget = n * k // 2
    pf = {p: {p} for p in images}
    rnd2 = random.Random(seed + 1)
    rounds = 0
    while len(c) < budget:
        take = min(batch, budget - len(c))
        if adaptive:
            res = fit(c, {"t.v1": 1}, pf)
            st = state_from_fit(res, images, judged_pairs(c))
            plan = plan_batch(st, SchedulerConfig(batch_size=take), rng_seed=seed * 100 + rounds)
            new = [(p.first, p.second) for p in plan.picks]
            srcs = [p.source for p in plan.picks]
        else:
            seen = {frozenset(x) for x in zip(c.photo_first, c.photo_second)}
            new, srcs = [], []
            while len(new) < take:
                a, b = rnd2.sample(images, 2)
                if frozenset((a, b)) not in seen:
                    seen.add(frozenset((a, b)))
                    new.append((a, b))
                    srcs.append("random")
        add = pd.DataFrame(rows(new, judge, "x"))
        add["source"] = srcs
        c = pd.concat([c, add], ignore_index=True)
        rounds += 1
    res = fit(c, {"t.v1": 1}, pf)
    s = res.scores.set_index("photo_sha256")
    t = pd.Series(truth).reindex(s.index)
    top = t >= t.quantile(0.9)
    return {"spearman": spearman(s.score, t), "mean_se": float(s.se.mean()),
            "top10_recall": float((s.score.rank(ascending=False) <= top.sum())[top].mean()),
            "calls": len(c), "home": res.home["t.v1"]}


def check_simulation():
    print("5. simulated run: adaptive vs random pairing, same budget (n=300, k=8)")
    out = []
    for seed in range(3):
        a = simulate(seed=seed, adaptive=True)
        r = simulate(seed=seed, adaptive=False)
        out.append((a, r))
        print(f"  seed {seed}: adaptive spearman {a['spearman']:.3f} se {a['mean_se']:.3f} "
              f"top10 {a['top10_recall']:.2f} | random spearman {r['spearman']:.3f} "
              f"se {r['mean_se']:.3f} top10 {r['top10_recall']:.2f}  (calls {a['calls']}/{r['calls']}, "
              f"home {a['home']:+.2f})")
    da = np.mean([a["spearman"] - r["spearman"] for a, r in out])
    dse = np.mean([a["mean_se"] - r["mean_se"] for a, r in out])
    ok(da > -0.005, f"adaptive Spearman no worse than random (mean diff {da:+.3f})")
    ok(dse < 0, f"adaptive mean SE lower than random (mean diff {dse:+.3f})")


if __name__ == "__main__":
    check_posterior()
    check_no_repeats_and_shares()
    check_repair()
    check_simulation()
    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    sys.exit(1 if ok.failed else 0)
