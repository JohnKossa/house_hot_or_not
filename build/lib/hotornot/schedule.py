"""Information-driven pair scheduler (SPEC section 4).

Plans the next batch of model calls from the current posterior. Pure planning:
no GPU, no store writes. The run loop judges the batch, appends to the store,
refits, and asks for the next batch.

Priority (untargeted, A-optimal):   gain_ij = 1/2 * log(1 + w_ij * R_ij)
  R_ij = Var(s_i - s_j) = S_ii + S_jj - 2 S_ij      (effective resistance)
  w_ij = p (1 - p), p = sigmoid(mu_i - mu_j)        (closeness of the match)
Targeted (shrink the variance of c's):  G_ij = (c' S u)^2 / (1/w + R),  u = e_i - e_j

Batch composition, in order of precedence:
  1. forced   -- bridges, disconnected components, under-connected images
  2. swap     -- a fixed share of pairs judged in one order only, asked reversed
                 (the only real replicate for a deterministic judge)
  3. random   -- a fixed share drawn uniformly from the candidate pool
                 (guards against chasing artifacts at p ~ 0.5; unbiased diagnostics)
  4. eig / targeted -- lazy greedy on the gain, with a rank-1 posterior update
                 after each pick so the batch doesn't pile onto one image

A pair already judged in an order is never asked in that order again: the
judge is deterministic, so a repeat carries no information.

Candidates (not all n^2 pairs): neighbors in current score order, a few
same-cell partners when cells are given (finding 14: within grade x age cell
pairs measure the deviation term), and a few random long links.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .graph import bridges, components

SOURCES = ("bootstrap", "bridge", "swap", "random", "eig", "targeted")


@dataclass
class SchedulerConfig:
    batch_size: int = 200
    random_share: float = 0.15      # SPEC: 10-20%
    swap_share: float = 0.05
    window: int = 6                 # score-order neighbors on each side
    n_same_cell: int = 3            # same-cell partners per image (when cells given)
    n_long: int = 2                 # random long links per image
    cross_cell_factor: float = 0.5  # gain multiplier for cross-cell pairs (when cells given)
    min_degree: int = 3             # images below this get forced pairs
    weight: str = "bt"              # "bt": w = p(1-p); "flat": w = 1
    max_forced_share: float = 0.5   # cap on forced pairs per batch


@dataclass
class PlanState:
    """Everything the planner needs, indexed by position in `images`."""
    images: list                      # photo ids (sha256) eligible for comparison
    mean: np.ndarray                  # current score estimate (logits)
    cov: np.ndarray                   # posterior covariance of the scores
    judged: set                       # ordered (first, second) photo pairs already asked
    cell: list | None = None          # cell label per image (e.g. grade x decade); None = no-CAMA
    weight: np.ndarray | None = None  # per-image multiplier in [0, 1] (e.g. visible_p)
    target: np.ndarray | None = None  # c vector for targeted mode

    def __post_init__(self):
        self.index = {p: k for k, p in enumerate(self.images)}


@dataclass
class Pick:
    first: str
    second: str
    source: str
    priority: float


@dataclass
class Plan:
    picks: list
    best_gain: float                  # top EIG/targeted gain before the batch (stopping rule)
    stats: dict = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([p.__dict__ for p in self.picks],
                            columns=["first", "second", "source", "priority"])


# -- building the state -----------------------------------------------------------

def judged_pairs(comparisons: pd.DataFrame) -> set:
    """Ordered (photo_first, photo_second) pairs from a store comparisons frame."""
    if comparisons.empty:
        return set()
    return set(zip(comparisons.photo_first, comparisons.photo_second))


def state_from_fit(res, images, judged: set, tau: float = 3.0, warm: dict | None = None,
                   cell: dict | None = None, weight: dict | None = None,
                   target: dict | None = None) -> PlanState:
    """Posterior over `images` from a FitResult (or None before any fit).
    Images the fit hasn't seen get the prior: mean from `warm` (matchmaking only,
    e.g. grade-seeded; never enters the fit) or 0, variance tau^2, independent."""
    images = list(dict.fromkeys(images))
    n = len(images)
    mean = np.array([float((warm or {}).get(p, 0.0)) for p in images])
    cov = np.eye(n) * tau ** 2
    if res is not None and len(res.scores):
        fitted = res.scores.photo_sha256.tolist()
        pos = {p: k for k, p in enumerate(fitted)}
        here = [k for k, p in enumerate(images) if p in pos]
        there = [pos[images[k]] for k in here]
        m = len(fitted)
        sub = np.asarray(res.cov)[:m, :m]
        mean[here] = res.scores.score.to_numpy()[there]
        cov[np.ix_(here, here)] = sub[np.ix_(there, there)]
    return PlanState(
        images=images, mean=mean, cov=cov, judged=set(judged),
        cell=[cell.get(p) for p in images] if cell else None,
        weight=np.array([float(weight.get(p, 1.0)) for p in images]) if weight else None,
        target=np.array([float(target.get(p, 0.0)) for p in images]) if target else None,
    )


# -- candidates -------------------------------------------------------------------

def _unordered_judged(st: PlanState) -> dict:
    """frozenset(i, j) -> set of judged orientations as (i, j) index tuples."""
    out: dict = {}
    for a, b in st.judged:
        i, j = st.index.get(a), st.index.get(b)
        if i is None or j is None or i == j:
            continue
        out.setdefault(frozenset((i, j)), set()).add((i, j))
    return out


def candidates(st: PlanState, cfg: SchedulerConfig, rng: random.Random) -> list[tuple[int, int]]:
    n = len(st.images)
    order = np.argsort(st.mean, kind="stable")
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    seen: set = set()
    out = []

    def add(i, j):
        if i == j:
            return
        key = (i, j) if i < j else (j, i)
        if key not in seen:
            seen.add(key)
            out.append(key)

    for i in range(n):
        r = rank[i]
        for d in range(1, cfg.window + 1):
            if r + d < n:
                add(i, int(order[r + d]))
    if st.cell is not None and cfg.n_same_cell:
        by_cell: dict = {}
        for i, c in enumerate(st.cell):
            if c is not None:
                by_cell.setdefault(c, []).append(i)
        for members in by_cell.values():
            if len(members) < 2:
                continue
            members = sorted(members, key=lambda k: st.mean[k])
            for t, i in enumerate(members):       # nearest in score within the cell
                for d in range(1, cfg.n_same_cell + 1):
                    if t + d < len(members):
                        add(i, members[t + d])
    if n > 1:
        for i in range(n):
            for _ in range(cfg.n_long):
                add(i, rng.randrange(n))
    return out


# -- connectivity repair --------------------------------------------------------------

def forced_pairs(st: PlanState, cfg: SchedulerConfig, rng: random.Random) -> list[tuple[int, int, str]]:
    """Pairs the batch must contain: link every non-largest component to the
    largest, cross every bridge with a second edge, and top up images whose
    degree is below cfg.min_degree. Partners are chosen close in score."""
    n = len(st.images)
    uj = _unordered_judged(st)
    edges = [tuple(k) for k in uj]
    deg = np.zeros(n, dtype=int)
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    out, used = [], set()

    def nearest(i, pool):
        pool = [p for p in pool if p != i and frozenset((i, p)) not in uj
                and frozenset((i, p)) not in used]
        if not pool:
            return None
        return min(pool, key=lambda p: (abs(st.mean[p] - st.mean[i]), rng.random()))

    def push(i, j, why):
        if j is None:
            return
        used.add(frozenset((i, j)))
        out.append((i, j, why))
        deg[i] += 1
        deg[j] += 1

    connected = [k for k in range(n) if deg[k] > 0]
    if edges:
        comp = components(n, edges)
        main = [k for k in connected if comp[k] == 0]
        # one link per isolated component that has edges (isolated images are topped up below)
        reps = {}
        for k in connected:
            if comp[k] != 0:
                reps.setdefault(comp[k], k)
        for c, k in reps.items():
            push(k, nearest(k, main), "bridge")
        for a, b in bridges(n, edges):
            # remove the bridge, then link the two sides with a second edge
            rest = [e for e in edges if frozenset(e) != frozenset((a, b))]
            side = components(n, rest)
            pool_b = [k for k in connected if side[k] == side[b]]
            pool_a = [k for k in connected if side[k] == side[a]]
            x = rng.choice(pool_a)
            push(x, nearest(x, pool_b), "bridge")
    anchors = connected or list(range(n))
    for k in np.argsort(deg, kind="stable"):
        k = int(k)
        while deg[k] < cfg.min_degree:
            j = nearest(k, anchors if anchors != [k] else list(range(n)))
            if j is None:
                break
            push(k, j, "bootstrap")
    return out


# -- gains and lazy greedy ---------------------------------------------------------------

def _w(st: PlanState, cfg: SchedulerConfig, i, j):
    if cfg.weight == "flat":
        return np.ones_like(np.asarray(i, dtype=float))
    p = 1.0 / (1.0 + np.exp(-(st.mean[i] - st.mean[j])))
    return np.maximum(p * (1 - p), 1e-6)


class _Posterior:
    """S_t = S_0 - sum_m a_m a_m' / c_m, kept as low-rank factors so each pick
    costs O(n k) instead of an O(n^2) update of the full matrix."""

    def __init__(self, cov, target=None):
        self.S0 = cov
        self.diag0 = np.diag(cov).copy()
        self.A: list = []       # a_m = S_{m-1} u_m
        self.c: list = []       # c_m = 1/w_m + u_m' S_{m-1} u_m
        self.target = target
        self.b0 = cov @ target if target is not None else None   # S_0 c

    def R(self, i, j):
        r = self.diag0[i] + self.diag0[j] - 2 * self.S0[i, j]
        for a, c in zip(self.A, self.c):
            r -= (a[i] - a[j]) ** 2 / c
        return r

    def cSu(self, i, j):
        v = self.b0[i] - self.b0[j]
        for a, c in zip(self.A, self.c):
            v -= (self.target @ a) * (a[i] - a[j]) / c
        return v

    def update(self, i, j, w):
        a = self.S0[:, i] - self.S0[:, j]
        for am, cm in zip(self.A, self.c):
            a = a - am * (am[i] - am[j]) / cm
        self.A.append(a)
        self.c.append(1.0 / w + (a[i] - a[j]))


def _gain(post: _Posterior, st: PlanState, cfg: SchedulerConfig, i, j, w, mult):
    R = post.R(i, j)
    if post.target is not None:
        return mult * post.cSu(i, j) ** 2 / (1.0 / w + R)
    return mult * 0.5 * np.log1p(w * R)


def _multiplier(st: PlanState, cfg: SchedulerConfig, i, j):
    m = 1.0
    if st.weight is not None:
        m *= float(st.weight[i] * st.weight[j])
    if st.cell is not None and st.cell[i] != st.cell[j]:
        m *= cfg.cross_cell_factor
    return m


# -- the plan ---------------------------------------------------------------------------------

def plan_batch(st: PlanState, cfg: SchedulerConfig | None = None, rng_seed: int = 0) -> Plan:
    cfg = cfg or SchedulerConfig()
    rng = random.Random(rng_seed)
    n = len(st.images)
    if n < 2:
        return Plan([], 0.0, {"reason": "fewer than 2 images"})
    uj = _unordered_judged(st)
    post = _Posterior(st.cov, st.target)
    picks: list = []
    taken: set = set()

    def orient(i, j):
        done = uj.get(frozenset((i, j)), set())
        if (i, j) in done and (j, i) in done:
            return None
        if (i, j) in done:
            return j, i
        if (j, i) in done:
            return i, j
        return (i, j) if rng.random() < 0.5 else (j, i)

    def take(i, j, source, prio, first_second=None):
        key = frozenset((i, j))
        if key in taken:
            return False
        o = first_second or orient(i, j)
        if o is None:
            return False
        taken.add(key)
        picks.append(Pick(st.images[o[0]], st.images[o[1]], source, float(prio)))
        post.update(i, j, float(_w(st, cfg, i, j)))
        return True

    B = cfg.batch_size
    # 1. forced
    forced = forced_pairs(st, cfg, rng)[: int(cfg.max_forced_share * B)]
    for i, j, why in forced:
        take(i, j, why, 0.0)

    # candidate pool and initial gains (vectorized)
    cand = [(i, j) for i, j in candidates(st, cfg, rng)
            if frozenset((i, j)) not in taken and orient(i, j) is not None]
    stats = {"images": n, "judged_pairs": len(uj), "candidates": len(cand),
             "forced": len(picks)}
    if not cand:
        return Plan(picks, 0.0, {**stats, "reason": "no candidates"})
    ci = np.array([c[0] for c in cand])
    cj = np.array([c[1] for c in cand])
    w = _w(st, cfg, ci, cj)
    mult = np.array([_multiplier(st, cfg, i, j) for i, j in cand])
    g0 = np.asarray(_gain(post, st, cfg, ci, cj, w, mult), dtype=float)
    best_gain = float(g0.max())

    # 2. swaps: pairs judged in exactly one order, asked the other way
    n_swap = int(round(cfg.swap_share * B))
    one_way = [(i, j) for k, done in uj.items() if len(done) == 1 for (i, j) in done]
    rng.shuffle(one_way)
    for i, j in one_way:
        if n_swap <= 0 or len(picks) >= B:
            break
        if take(i, j, "swap", 0.0, first_second=(j, i)):
            n_swap -= 1

    # 3. random share, uniform over the candidate pool
    n_rand = int(round(cfg.random_share * B))
    for k in rng.sample(range(len(cand)), len(cand)):
        if n_rand <= 0 or len(picks) >= B:
            break
        i, j = cand[k]
        if take(i, j, "random", float(g0[k])):
            n_rand -= 1

    # 4. lazy greedy on the gain. Untargeted gains only fall as information
    # accrues (submodular), so lazy evaluation is exact; for targeted gains it
    # is a heuristic (|c'Su| can grow), which is acceptable for matchmaking.
    src = "targeted" if st.target is not None else "eig"
    heap = [(-float(g), k) for k, g in enumerate(g0)]
    heapq.heapify(heap)
    while heap and len(picks) < B:
        negg, k = heapq.heappop(heap)
        i, j = cand[k]
        if frozenset((i, j)) in taken:
            continue
        g = float(_gain(post, st, cfg, i, j, float(w[k]), float(mult[k])))
        if heap and g < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g, k))     # stale: re-score and requeue
            continue
        take(i, j, src, g)

    # interrupted batches should keep the mix: forced first, the rest interleaved
    head = [p for p in picks if p.source in ("bridge", "bootstrap")]
    tail = [p for p in picks if p.source not in ("bridge", "bootstrap")]
    rng.shuffle(tail)
    stats.update({s: sum(p.source == s for p in picks) for s in SOURCES})
    return Plan(head + tail, best_gain, stats)


def a_optimality(st: PlanState) -> float:
    """Trace of the posterior covariance restricted to the images: the quantity
    untargeted scheduling drives down (mean score variance x n)."""
    return float(np.trace(st.cov))
