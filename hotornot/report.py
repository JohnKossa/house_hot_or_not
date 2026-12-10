"""Standard read-out for a scale, straight from the store.

Uses pairs judged in BOTH orders. For each such pair (a, b), with
d = logit(first) - logit(second) for each order:

  content = a's order-free advantage in logits: mean over the two orders of
            (d if a was shown first else -d), multiplied by the scale's
            polarity so reverse-keyed variants point the same way as their family
  slot    = mean of d over the two orders: the first-slot advantage

Then compares content with seed differences (a - b): grade, effective age,
actual age, overall and within each grade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sym(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Each pair once as (a, b) and once as (b, a): differences negate.

    Which house is called "a" is arbitrary, and rank statistics on pair
    differences change with that choice. Stacking both orientations makes them
    orientation-invariant (every variable is then symmetric around 0).
    """
    neg = df[cols].copy()
    neg[cols] = -neg[cols]
    return pd.concat([df[cols], neg], ignore_index=True)


def _spearman(x, y) -> float:
    d = _sym(pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}), ["x", "y"])
    return float(d.x.rank().corr(d.y.rank())) if len(d) > 4 else float("nan")


def _resid(y, z):
    a = np.c_[np.ones(len(z)), z]
    b, *_ = np.linalg.lstsq(a, y, rcond=None)
    return y - a @ b


def paired(store, scale, temperature: float = 1.0) -> pd.DataFrame:
    """One row per unordered pair judged in both orders."""
    # current version only: older versions may differ in wording and polarity
    c = store.comparisons(scale=scale.name, prompt_id=scale.prompt_id, judge_type="model",
                          temperature=temperature)
    c = c[c["source"] != "photo_dup"]
    c["d"] = c["logit_a"] - c["logit_b"]
    c["a"] = np.minimum(c.folio_first, c.folio_second)
    c["b"] = np.maximum(c.folio_first, c.folio_second)
    c["x"] = np.where(c.folio_first == c.a, c.d, -c.d)  # a's advantage in this order
    c["choice_first"] = c["choice"] == "A"
    g = c.groupby(["prompt_id", "a", "b"])
    out = g.agg(n=("d", "size"), content=("x", "mean"), slot=("d", "mean"),
                x_min=("x", "min"), x_max=("x", "max"), first_rate=("choice_first", "mean")).reset_index()
    out = out[out["n"] >= 2].copy()
    out["content"] *= scale.polarity
    out["order_flip"] = np.sign(out.x_min) != np.sign(out.x_max)
    return out


def report(store, scale, seed: pd.DataFrame | None = None, temperature: float = 1.0) -> str:
    p = paired(store, scale, temperature)
    if p.empty:
        return f"{scale.name}: no pairs judged in both orders yet"
    seed = (seed if seed is not None else store.seed()).set_index("folio_id")
    for col, src in (("d_grade", "grade_rank"), ("d_eff_age", "effective_age"), ("d_act_age", "actual_age")):
        p[col] = seed.reindex(p.a)[src].values - seed.reindex(p.b)[src].values
    p["g_a"], p["g_b"] = seed.reindex(p.a)["grade_rank"].values, seed.reindex(p.b)["grade_rank"].values

    L = []
    pol = " (asks for the worse house; scores flipped to the construct's direction)" if scale.polarity < 0 else ""
    L.append(f"=== {scale.name} [{', '.join(p.prompt_id.unique())}]{pol}: {len(p)} pairs in both orders")
    L.append(f"slot effect (logits, + = favors first image): mean {p.slot.mean():+.2f}, SD {p.slot.std():.2f}")
    L.append(f"picks first image: {p.first_rate.mean():.0%}    order flips: {p.order_flip.mean():.0%}")
    L.append(f"content signal: SD {p.content.std():.2f} logits, mean |content| {p.content.abs().mean():.2f}")

    q = p.dropna(subset=["d_grade", "d_eff_age", "d_act_age"])
    L.append("\nSpearman(content, difference a - b), all pairs:")
    L.append(f"  grade {_spearman(q.content, q.d_grade):+.2f}   effective age {_spearman(q.content, q.d_eff_age):+.2f}"
             f"   actual age {_spearman(q.content, q.d_act_age):+.2f}")
    cols = ["content", "d_grade", "d_eff_age", "d_act_age"]
    R = _sym(q, cols).rank()
    R = (R - R.mean()) / R.std()
    A = np.c_[np.ones(len(R)), R[cols[1:]].values]
    beta, *_ = np.linalg.lstsq(A, R.content.values, rcond=None)
    res = R.content.values - A @ beta
    # stacked rows are not independent: SEs use the number of pairs, not 2x
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (res @ res) / (len(q) - A.shape[1]) )
    L.append("rank regression of content on grade + effective age + actual age:")
    L.append("  " + "   ".join(f"{n} {b:+.2f} (SE {e:.2f})" for n, b, e in
                               zip(["grade", "eff_age", "act_age"], beta[1:], se[1:]))
             + f"   R2 {1 - res @ res / (R.content.values @ R.content.values):.2f}")

    same = q[q.g_a == q.g_b]
    if len(same) > 2:
        L.append(f"\nwithin grade ({len(same)} same-grade pairs): condition signal = Spearman(content, -d_eff_age)")
        rows = []
        for g, x in same.groupby("g_a"):
            nz = x[x.d_eff_age != 0]
            rows.append({"grade": f"{g:g}", "pairs": len(x),
                         "spearman": round(_spearman(x.content, -x.d_eff_age), 2),
                         "agree": f"{(np.sign(nz.content) == np.sign(-nz.d_eff_age)).mean():.2f}" if len(nz) else ""})
        nz = same[same.d_eff_age != 0]
        rows.append({"grade": "all", "pairs": len(same),
                     "spearman": round(_spearman(same.content, -same.d_eff_age), 2),
                     "agree": f"{(np.sign(nz.content) == np.sign(-nz.d_eff_age)).mean():.2f}"})
        L.append(pd.DataFrame(rows).to_string(index=False))
        rr = _sym(same, ["content", "d_eff_age", "d_act_age"]).rank()
        pc = np.corrcoef(_resid(rr.content.values, rr.d_act_age.values),
                         _resid(rr.d_eff_age.values, rr.d_act_age.values))[0, 1]
        rng = np.random.default_rng(0)
        bs = [_spearman(*(lambda y: (y.content, -y.d_eff_age))(same.iloc[rng.integers(0, len(same), len(same))]))
              for _ in range(2000)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        L.append(f"  all same-grade 95% bootstrap CI [{lo:.2f}, {hi:.2f}];"
                 f" partial (holding actual age) {-pc:+.2f}")
    return "\n".join(L)
