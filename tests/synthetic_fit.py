"""Synthetic check of hotornot.fit: known true scores -> simulated judge -> fit.

Run: python tests/synthetic_fit.py   (no GPU / torch needed)

Simulated judge, in logits, matching what the pilot showed:
  d = h + pol * scale * (s_i - s_j) + noise,  h = +0.6 (first-slot bias),
  plus a few folios sharing one photo (tied truth).
Checks: rank recovery, home-advantage recovery, 95% interval coverage,
polarity handling, and what a fragmented (pilot-like) graph does.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotornot.fit import fit  # noqa: E402


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def simulate(n_img=400, k=8, h=0.6, scale=1.5, noise=1.0, pol=1, pairing="random", seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(0, 1, n_img)
    photos = [f"img{i:04d}" for i in range(n_img)]
    folios = {p: [f"F{i:04d}"] for i, p in enumerate(photos)}
    folios[photos[0]].append("F9999")            # a shared photo (duplex halves)
    pairs = []
    if pairing == "random":                      # ~k comparisons per image, connected w.h.p.
        for _ in range(n_img * k // 2):
            i, j = rng.choice(n_img, 2, replace=False)
            pairs.append((i, j))
    elif pairing == "matching":                  # pilot-like: mostly disjoint pairs
        perm = rng.permutation(n_img)
        pairs = [(perm[2 * t], perm[2 * t + 1]) for t in range(n_img // 2)]
        pairs += [tuple(rng.choice(n_img, 2, replace=False)) for _ in range(n_img // 6)]
    rows = []
    for i, j in pairs:
        if rng.random() < 0.5:
            i, j = j, i
        d = h + pol * scale * (truth[i] - truth[j]) + rng.normal(0, noise)
        rows.append({"photo_first": photos[i], "photo_second": photos[j],
                     "folio_first": folios[photos[i]][0], "folio_second": folios[photos[j]][0],
                     "prompt_id": "test.v1", "logit_a": 20 + d / 2, "logit_b": 20 - d / 2,
                     "source": "probe"})
    return pd.DataFrame(rows), pd.Series(truth, index=photos), {p: set(f) for p, f in folios.items()}


def check(name, **kw):
    pol = kw.get("pol", 1)
    c, truth, pf = simulate(**kw)
    for method in ("hodge", "bt"):
        r = fit(c, {"test.v1": pol}, pf, method=method)
        s = r.scores.set_index("photo_sha256")
        t = truth.reindex(s.index)
        rho = spearman(s.score, t)
        line = f"[{name:9s} {method:5s}] comps={len(r.components):3d} spearman={rho:+.3f} home={r.home['test.v1']:+.2f}"
        if method == "hodge":
            # coverage: true score (on the fitted scale) within +-1.96 SE
            scale = kw.get("scale", 1.5)
            big = s.component == 0
            est, se, tt = s.score[big], s.se[big], t[big] * scale
            off = (est - tt).mean()                       # location is arbitrary per component
            cover = ((est - off - tt).abs() <= 1.96 * se).mean()
            line += f" sigma={r.sigma:.2f} explained={r.explained:.0%} coverage95={cover:.0%}"
        print(line)
    return r


if __name__ == "__main__":
    check("baseline", n_img=400, k=8)
    check("polarity", n_img=400, k=8, pol=-1)
    check("noisy", n_img=400, k=8, noise=3.0)
    check("k=4", n_img=400, k=4)
    r = check("pilotlike", n_img=400, pairing="matching")
    print(f"           pilot-like graph: {len(r.components)} components, largest {r.components[:5]}")
