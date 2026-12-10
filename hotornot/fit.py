"""Fit latent scores from stored pairwise judgments.

Unit of comparison = the IMAGE (photo hash), not the folio: folios sharing one
photo get one tied score. Scores come back in the construct's direction
(polarity flips reverse-keyed wordings), with a position-bias (home-advantage)
term per prompt_id.

Two methods, same design matrix. Row r compares image i (shown first) with j:

  hodge (default)  least squares on the judge's raw logit difference
                   d_r = logit(A) - logit(B) = h_prompt + pol * (s_i - s_j) + e_r
                   This is HodgeRank (Jiang, Lim, Yao & Ye 2011): ranking as a
                   least-squares problem on the comparison graph (a graph
                   Laplacian solve). It uses the logits directly, so it needs
                   no temperature. The residual share measures inconsistency
                   (intransitivity + noise).
  bt               Bradley-Terry with soft outcomes p_r = sigmoid(d_r / T),
                   fitted by Newton's method. Scale depends on T, which should
                   eventually be calibrated against human judgments.

Both put a Gaussian prior (SD `tau`) on the scores, which identifies them
(within each connected component, only differences are identified by the
data) and gives a Laplace posterior covariance Sigma: the same matrix the
scheduler uses (effective resistance R_ij = Sigma_ii + Sigma_jj - 2 Sigma_ij).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FitResult:
    method: str
    scores: pd.DataFrame          # per image: photo_sha256, score, se, n_comparisons, component, folios
    home: dict                    # prompt_id -> home advantage (logits, raw wording frame)
    home_se: dict
    sigma: float                  # residual SD (hodge) or nan
    explained: float              # share of variance of d explained by the fit
    n_comparisons: int
    components: list              # component sizes, largest first
    cov: np.ndarray | None = field(default=None, repr=False)
    params: dict = field(default_factory=dict)

    def folio_scores(self) -> pd.DataFrame:
        f = self.scores.explode("folios").rename(columns={"folios": "folio_id"})
        return f.reset_index(drop=True)

    def summary(self) -> str:
        s = self.scores
        lines = [
            f"{self.method}: {len(s)} images, {self.n_comparisons} comparisons, "
            f"{len(self.components)} component(s); largest {self.components[:5]}",
            "home advantage (logits, + = first image): "
            + ", ".join(f"{k} {v:+.2f} (SE {self.home_se[k]:.2f})" for k, v in self.home.items()),
        ]
        n_pairs = self.params.get("n_unique_pairs", self.n_comparisons)
        cycles = n_pairs - len(s) + len(self.components)
        lines.append(f"independent cycles in the comparison graph: {cycles} "
                     f"(consistency can only be measured on cycles)")
        if self.method == "hodge":
            lines.append(f"residual SD {self.sigma:.2f} logits; fit explains {self.explained:.0%} "
                         f"of the variance of the judge's logit differences"
                         + ("  [few cycles: mostly overfit]" if cycles < 0.5 * len(s) else ""))
        lines.append(f"score SD {s.score.std():.2f}; median SE {s.se.median():.2f}; "
                     f"comparisons per image: median {s.n_comparisons.median():.0f}, "
                     f"min {s.n_comparisons.min()}, max {s.n_comparisons.max()}")
        return "\n".join(lines)


def _components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    sizes = np.bincount(comp)
    order = np.argsort(-sizes)            # relabel so component 0 is the largest
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[comp], sorted(sizes.tolist(), reverse=True)


def design(comparisons: pd.DataFrame, polarity: dict):
    """comparisons: rows with photo_first, photo_second, folio_first, folio_second,
    prompt_id, logit_a, logit_b. polarity: prompt_id -> +1/-1."""
    c = comparisons.dropna(subset=["logit_a", "logit_b"]).copy()
    c = c[c["source"] != "photo_dup"] if "source" in c else c  # dup rows repeat a call
    images = pd.Index(sorted(set(c.photo_first) | set(c.photo_second)))
    prompts = pd.Index(sorted(c.prompt_id.unique()))
    i = images.get_indexer(c.photo_first)
    j = images.get_indexer(c.photo_second)
    k = prompts.get_indexer(c.prompt_id)
    pol = c.prompt_id.map(polarity).fillna(1).to_numpy(float)
    n, m = len(images), len(c)
    X = np.zeros((m, n + len(prompts)))
    X[np.arange(m), i] = pol
    X[np.arange(m), j] = -pol
    X[np.arange(m), n + k] = 1.0
    d = (c.logit_a - c.logit_b).to_numpy(float)
    return c, images, prompts, X, d, i, j


def fit(comparisons: pd.DataFrame, polarity: dict, photo_folios: dict | None = None,
        method: str = "hodge", tau: float = 3.0, temperature: float = 1.0,
        max_iter: int = 50) -> FitResult:
    c, images, prompts, X, d, i, j = design(comparisons, polarity)
    n, m = len(images), len(d)
    P = np.zeros(X.shape[1])
    P[:n] = 1.0 / tau ** 2          # prior precision on scores
    P[n:] = 1e-6                    # (nearly) flat on home advantage

    if method == "hodge":
        sigma2 = 1.0
        XtX, Xty = X.T @ X, X.T @ d
        for _ in range(20):
            A = XtX / sigma2 + np.diag(P)
            beta = np.linalg.solve(A, Xty / sigma2)
            res = d - X @ beta
            Ainv = np.linalg.inv(A)
            df = np.trace(Ainv @ XtX) / sigma2           # effective parameters
            # floor: a deterministic judge on a cycle-free graph can fit exactly,
            # which would send sigma -> 0 and make the system singular
            new = max(float(res @ res) / max(m - df, 1.0), 1e-2)
            if abs(new - sigma2) < 1e-6 * sigma2:
                sigma2 = new
                break
            sigma2 = new
        cov = np.linalg.inv(XtX / sigma2 + np.diag(P))
        resid = d - X @ beta
        explained = 1 - float(np.var(resid)) / float(np.var(d)) if np.var(d) > 0 else float("nan")
        sigma = float(np.sqrt(sigma2))
    elif method == "bt":
        p = 1.0 / (1.0 + np.exp(-d / temperature))
        beta = np.zeros(X.shape[1])
        for _ in range(max_iter):
            z = X @ beta
            q = 1.0 / (1.0 + np.exp(-z))
            g = X.T @ (p - q) - P * beta
            H = (X * (q * (1 - q))[:, None]).T @ X + np.diag(P)
            step = np.linalg.solve(H, g)
            beta += step
            if np.max(np.abs(step)) < 1e-8:
                break
        q = 1.0 / (1.0 + np.exp(-(X @ beta)))
        cov = np.linalg.inv((X * (q * (1 - q))[:, None]).T @ X + np.diag(P))
        sigma, explained = float("nan"), float("nan")
    else:
        raise ValueError(f"unknown method {method!r}")

    comp, sizes = _components(n, zip(i, j))
    se = np.sqrt(np.diag(cov))
    ncomp = np.bincount(np.r_[i, j], minlength=n)
    if photo_folios is None:
        photo_folios = {}
        for col_p, col_f in (("photo_first", "folio_first"), ("photo_second", "folio_second")):
            for ph, fo in zip(c[col_p], c[col_f]):
                photo_folios.setdefault(ph, set()).add(fo)
    scores = pd.DataFrame({
        "photo_sha256": images, "score": beta[:n], "se": se[:n], "n_comparisons": ncomp,
        "component": comp,
        "folios": [sorted(photo_folios.get(ph, [])) for ph in images],
    })
    return FitResult(
        method=method, scores=scores,
        home={p: float(beta[n + k]) for k, p in enumerate(prompts)},
        home_se={p: float(se[n + k]) for k, p in enumerate(prompts)},
        sigma=sigma, explained=explained, n_comparisons=m, components=sizes, cov=cov,
        params={"tau": tau, "temperature": temperature, "prompts": list(prompts),
                "n_unique_pairs": len({frozenset(e) for e in zip(i, j)})},
    )


def photo_folio_map(store) -> dict:
    out: dict = {}
    for ph, fo in store.conn.execute("SELECT photo_sha256, folio_id FROM photos"):
        out.setdefault(ph, set()).add(fo)
    return out


def load_for_fit(store, scale, extra_prompts=None, scales=None, sources=None):
    prompts = [scale.prompt_id] + list(extra_prompts or [])
    pol = {scale.prompt_id: scale.polarity}
    for sc in (scales or {}).values():
        if sc.prompt_id in prompts:
            pol[sc.prompt_id] = sc.polarity
    qs = ",".join("?" * len(prompts))
    where, params = f"prompt_id IN ({qs})", tuple(prompts)
    if sources:
        where += f" AND source IN ({','.join('?' * len(sources))})"
        params += tuple(sources)
    return store.comparisons(judge_type="model", where=where, params=params), pol


def split_half(c: pd.DataFrame, pol: dict, photo_folios=None, method="hodge", tau=3.0,
               temperature=1.0, rng_seed: int = 0) -> dict:
    """Split unordered image pairs (with both their orders) into two random
    halves, fit each, and correlate scores on images in the largest component
    of both halves. Spearman-Brown projects to full length."""
    key = c.apply(lambda r: "|".join(sorted((r.photo_first, r.photo_second))), axis=1)
    uniq = key.drop_duplicates().sample(frac=1, random_state=rng_seed).tolist()
    half = set(uniq[: len(uniq) // 2])
    r1 = fit(c[key.isin(half)], pol, photo_folios, method, tau, temperature)
    r2 = fit(c[~key.isin(half)], pol, photo_folios, method, tau, temperature)
    s1 = r1.scores[r1.scores.component == 0].set_index("photo_sha256").score
    s2 = r2.scores[r2.scores.component == 0].set_index("photo_sha256").score
    common = s1.index.intersection(s2.index)
    rho = float(s1[common].rank().corr(s2[common].rank())) if len(common) > 2 else float("nan")
    return {"n_images": len(common), "split_half": rho,
            "spearman_brown": 2 * rho / (1 + rho) if rho == rho and rho > -1 else float("nan"),
            "components": (len(r1.components), len(r2.components))}


def fit_scale(store, scale, method="hodge", tau=3.0, temperature=1.0,
              extra_prompts: list | None = None, scales: dict | None = None,
              sources: list | None = None) -> FitResult:
    """Fit a scale's current prompt (optionally pooled with other prompt_ids of
    the same construct, e.g. a reverse-keyed variant, each with its own home
    advantage and polarity)."""
    c, pol = load_for_fit(store, scale, extra_prompts, scales, sources)
    return fit(c, pol, photo_folio_map(store), method=method, tau=tau, temperature=temperature)


def save_fit(store, scale, res: FitResult, filter_spec: dict | None = None) -> int:
    from .store import _now
    cur = store.conn.execute(
        "INSERT INTO fits (created_at, scale, prompt_id, method, filter_json, params_json, n_comparisons) "
        "VALUES (?,?,?,?,?,?,?)",
        (_now(), scale.name, ",".join(res.params.get("prompts", [])), res.method,
         json.dumps(filter_spec or {}),
         json.dumps({**res.params, "home": res.home, "sigma": res.sigma, "explained": res.explained,
                     "components": res.components[:20]}), res.n_comparisons))
    fit_id = cur.lastrowid
    f = res.folio_scores()
    store.conn.executemany(
        "INSERT OR REPLACE INTO fit_scores (fit_id, folio_id, score, se, n_comparisons) VALUES (?,?,?,?,?)",
        [(fit_id, r.folio_id, float(r.score), float(r.se), int(r.n_comparisons))
         for r in f.itertuples() if isinstance(r.folio_id, str)])
    store.conn.commit()
    return fit_id


def validate(res: FitResult, seed: pd.DataFrame, label: str = "effective_age",
             sign: int = -1, min_component: int = 1) -> str:
    """House-level Spearman of score with sign*label, overall and within grade.
    One row per image (shared photos counted once). Restricted to components of
    at least `min_component` images, since scores in different components are
    not on a common scale."""
    sz = pd.Series(res.components)
    keep = set(np.where(sz.values >= min_component)[0])
    s = res.scores[res.scores.component.isin(keep)].copy()
    s["folio_id"] = s.folios.map(lambda f: f[0] if f else None)
    s = s.merge(seed[["folio_id", "grade_rank", label, "actual_age"]], on="folio_id", how="left")
    s = s.dropna(subset=[label])
    sp = lambda x, y: float(pd.Series(x).rank().corr(pd.Series(y).rank())) if len(x) > 2 else float("nan")
    lines = [f"{len(s)} images in components of >= {min_component} images"]
    lines.append(f"Spearman(score, {'-' if sign < 0 else ''}{label}) {sp(s.score, sign * s[label]):+.2f}   "
                 f"grade {sp(s.score, s.grade_rank):+.2f}   actual age {sp(s.score, -s.actual_age):+.2f} (vs -age)")
    t = s.dropna(subset=["actual_age"])
    if len(t) > 5:
        R = t[["score", label, "actual_age"]].rank()
        a = np.c_[np.ones(len(R)), R.actual_age.values]
        res = lambda y: y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
        Rl = (sign * t[label]).rank().values
        pc = np.corrcoef(res(R.score.values), res(Rl))[0, 1]
        lines.append(f"partial Spearman with {'-' if sign < 0 else ''}{label}, holding actual age: {pc:+.2f}")
    rows = []
    for g, x in s.groupby("grade_rank"):
        rows.append({"grade": f"{g:g}", "images": len(x), f"spearman vs {'-' if sign < 0 else ''}{label}":
                     round(sp(x.score, sign * x[label]), 2)})
    if rows:
        lines.append(pd.DataFrame(rows).to_string(index=False))
    return "\n".join(lines)


def disagreements(res: FitResult, seed: pd.DataFrame, label: str = "effective_age", sign: int = -1,
                  n: int | None = 20, min_component: int = 1) -> pd.DataFrame:
    """Images where the photo score and the CAMA label disagree most: the
    largest gaps between percentile rank of score and of sign*label, within
    grade (so the halo doesn't masquerade as disagreement). n=None returns the
    whole ranked list (for a screened walk, see `screen_disagreements`)."""
    sz = pd.Series(res.components)
    keep = set(np.where(sz.values >= min_component)[0])
    s = res.scores[res.scores.component.isin(keep)].copy()
    s["folio_id"] = s.folios.map(lambda f: f[0] if f else None)
    s = s.merge(seed, on="folio_id", how="left").dropna(subset=[label])
    s["score_pct"] = s.groupby("grade_rank").score.rank(pct=True)
    s["label_pct"] = (sign * s[label]).groupby(s.grade_rank).rank(pct=True)
    s["gap"] = s.score_pct - s.label_pct
    s["direction"] = np.where(s.gap > 0, "photo looks BETTER than CAMA says", "photo looks WORSE than CAMA says")
    cols = ["folio_id", "grade", "year_built", "effective_year", "effective_age", "actual_age",
            "score", "se", "n_comparisons", "score_pct", "label_pct", "gap", "direction", "folios"]
    out = s.reindex(s.gap.abs().sort_values(ascending=False).index)
    if n is not None:
        out = out.head(n)
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)


def screen_disagreements(ranked: pd.DataFrame, p_usable, n: int = 20,
                         threshold: float = 0.5) -> pd.DataFrame:
    """Second pass over a ranked disagreement list: check each photo with a
    usability screen (`p_usable(row) -> P(photo is usable)`) and keep walking
    past flagged photos, so an obscured house doesn't use up a review slot.
    Stops once n clean disagreements are found. Returns every row screened, in
    rank order, with `screen_p` and `flagged` columns."""
    rows, clean = [], 0
    for _, row in ranked.iterrows():
        p = float(p_usable(row))
        flagged = p < threshold
        rows.append({**dict(row), "screen_p": p, "flagged": flagged})
        if not flagged:
            clean += 1
            if clean >= n:
                break
    if not rows:
        return ranked.head(0).assign(screen_p=pd.Series(dtype=float), flagged=pd.Series(dtype=bool))
    return pd.DataFrame(rows).reset_index(drop=True)
