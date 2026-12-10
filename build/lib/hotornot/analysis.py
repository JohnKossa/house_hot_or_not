"""Analysis toolkit: re-aggregate a campaign's raw comparisons by any grouping.

Nothing here touches the GPU. A grouping is a column joined on parcel id,
from the campaign's CAMA snapshot (including `extra` columns) or from a CSV
the office supplies (parcel_id + any columns), so photos-only campaigns can
group too. Scores are in the scale's construct direction: higher = better
on the construct (polarity already applied by the fit).

Tools (each returns a JSON-safe dict with a `table` of records):
  group_summary      mean score per group with SE from the posterior
                     (Var(c's) = c' S c), within-group spread, cross-group
                     links, and flags for groups joined by a bridge or not
                     joined at all
  hierarchy          refit the raw comparisons as score = level effects
                     (e.g. region + neighborhood) + parcel deviation, with
                     variance components estimated by EM, so thin groups
                     borrow strength from their parent
  head_to_head       for every pair of groups, how often a house from one was
                     judged better than a house from the other, from
                     cross-group comparisons only, position bias removed
  compare_groupings  share of score variance each candidate grouping explains
                     (eta^2, omega^2, and omega^2 over score reliability)
  merge_candidates   adjacent groups (optionally within a parent) whose
                     population means can't be told apart (measurement error +
                     sampling of houses within each group)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .fit import design, fit
from .graph import bridges, components
from .runtime import campaign_photos, load_spec, pinned_comparisons
from .store import Store

NONE = "(none)"


class AnalysisError(ValueError):
    pass


# -- loading ---------------------------------------------------------------------------

class CampaignData:
    """Pinned comparisons, the fit, and image -> parcel mapping for one campaign."""

    def __init__(self, store: Store, campaign_id: str, tau: Optional[float] = None):
        self.store, self.campaign_id = store, campaign_id
        self.spec = load_spec(store, campaign_id)
        if self.spec is None:
            raise AnalysisError(f"no campaign {campaign_id!r}")
        self.photos = campaign_photos(store, campaign_id)
        self.c = pinned_comparisons(store, self.spec, set(self.photos.photo_sha256))
        if self.c.empty:
            raise AnalysisError(f"campaign {campaign_id!r} has no comparisons yet")
        self.pol = {self.spec.prompt_id: self.spec.polarity}
        pf: dict = {}
        for r in self.photos.itertuples():
            pf.setdefault(r.photo_sha256, set()).add(r.folio_id)
        self.res = fit(self.c, self.pol, pf, tau=tau or self.spec.tau)
        self.scores = self.res.scores.reset_index(drop=True)
        self.n = len(self.scores)
        self.S = np.asarray(self.res.cov)[: self.n, : self.n]
        self.idx = {p: k for k, p in enumerate(self.scores.photo_sha256)}
        # an image belongs to its first parcel for grouping (shared photos are rare; reported)
        self.folio_of = (self.photos.sort_values("folio_id").groupby("photo_sha256").folio_id.first())
        self.shared = int((self.photos.groupby("photo_sha256").folio_id.count() > 1).sum())

    def edges(self) -> list[tuple[int, int]]:
        e = {frozenset((self.idx[a], self.idx[b])) for a, b in zip(self.c.photo_first, self.c.photo_second)
             if a in self.idx and b in self.idx and a != b}
        return [tuple(sorted(x)) for x in e]

    def image_groups(self, folio_groups: pd.Series) -> np.ndarray:
        """Group label per fitted image (NONE when the parcel has no value)."""
        f = self.scores.photo_sha256.map(self.folio_of)
        g = f.map(folio_groups)
        return np.array([NONE if (v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "")
                         else str(v) for v in g], dtype=object)


def load_groups(store: Store, columns: list[str], groups_file: Optional[Path] = None) -> pd.DataFrame:
    """folio_id + the requested columns, from a CSV or the latest CAMA snapshot."""
    if groups_file:
        df = pd.read_csv(groups_file, dtype=str)
        lower = {c.lower(): c for c in df.columns}
        idc = lower.get("parcel_id") or lower.get("folio_id") or df.columns[0]
        df = df.rename(columns={idc: "folio_id"})
        where = Path(groups_file).name
    else:
        try:
            seed = store.seed()
        except LookupError:
            raise AnalysisError("no CAMA snapshot in this campaign; pass --groups-file with parcel_id + "
                                "group columns")
        extra = pd.json_normalize(seed.extra_json.map(lambda s: json.loads(s) if s else {}))
        df = pd.concat([seed.drop(columns=["extra_json"]).reset_index(drop=True), extra], axis=1)
        where = "the CAMA snapshot"
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise AnalysisError(f"{missing} not in {where}; available: {', '.join(map(str, df.columns))}")
    df["folio_id"] = df["folio_id"].astype(str).str.strip()
    return df.drop_duplicates("folio_id")[["folio_id", *columns]]


def _p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def _sampling_var(s: np.ndarray, se: np.ndarray, m: np.ndarray) -> float:
    """Variance of a group's mean as an estimate of its POPULATION mean:
    (within-group variance of true scores) / n. The fitted scores are
    posterior means, which are less spread out than the true scores
    (s = s_hat + e with e independent of s_hat), so the members' mean SE^2 is
    ADDED to the observed variance. Zero for a group of one."""
    k = int(m.sum())
    if k < 2:
        return 0.0
    true_var = float(s[m].var(ddof=1)) + float((se[m] ** 2).mean())
    return true_var / k


# -- tools --------------------------------------------------------------------------------

def group_summary(cd: CampaignData, folio_groups: pd.Series, by: str) -> dict:
    g = cd.image_groups(folio_groups)
    s = cd.scores.score.to_numpy()
    se_all = cd.scores.se.to_numpy()
    labels = sorted(set(g))
    gid = {k: t for t, k in enumerate(labels)}
    gi = np.array([gid[x] for x in g])
    # group graph: cross-group comparison edges (parallel edges kept: a link of 3 comparisons isn't a bridge)
    cross = [(gi[i], gi[j]) for i, j in cd.edges() if gi[i] != gi[j]]
    n_cross = np.zeros(len(labels), dtype=int)
    for a, b in cross:
        n_cross[a] += 1
        n_cross[b] += 1
    comp = components(len(labels), cross) if labels else []
    br = bridges(len(labels), cross)
    on_bridge = {x for e in br for x in e}
    rows = []
    for k, lab in enumerate(labels):
        m = gi == k
        c = m / m.sum()
        se_meas = math.sqrt(max(c @ cd.S @ c, 0.0))
        rows.append({by: lab, "images": int(m.sum()), "mean_score": float(c @ s),
                     "se": float(se_meas),
                     "se_population": float(math.sqrt(se_meas ** 2 + _sampling_var(s, se_all, m))),
                     "sd_within": float(s[m].std(ddof=1)) if m.sum() > 1 else None,
                     "min": float(s[m].min()), "max": float(s[m].max()),
                     "cross_group_comparisons": int(n_cross[k]),
                     "linked_by_bridge": k in on_bridge,
                     "disconnected": bool(comp[k] != 0) if len(labels) > 1 else False})
    df = pd.DataFrame(rows).sort_values("mean_score", ascending=False)
    df.insert(1, "rank", range(1, len(df) + 1))
    return {"tool": "groups", "by": by, "images": cd.n, "groups": len(labels),
            "groups_disconnected": int(df.disconnected.sum()), "groups_on_bridge": int(df.linked_by_bridge.sum()),
            "shared_photos": cd.shared, "table": records(df)}


def head_to_head(cd: CampaignData, folio_groups: pd.Series, by: str, min_n: int = 1) -> dict:
    g = dict(zip(cd.scores.photo_sha256, cd.image_groups(folio_groups)))
    c = cd.c.dropna(subset=["logit_a", "logit_b"])
    c = c[c.source != "photo_dup"]
    h = cd.res.home.get(cd.spec.prompt_id, 0.0)
    pol = cd.spec.polarity
    ga, gb = c.photo_first.map(g), c.photo_second.map(g)
    d = (c.logit_a - c.logit_b - h) * pol            # > 0: first image better on the construct
    p_first_better = 1 / (1 + np.exp(-d))
    agg: dict = {}
    for a, b, p in zip(ga, gb, p_first_better):
        if a == b or NONE in (a, b):
            continue
        lo, hi = sorted((a, b))
        p_lo = p if a == lo else 1 - p
        x = agg.setdefault((lo, hi), [0, 0.0, 0])
        x[0] += 1
        x[1] += p_lo
        x[2] += int(p_lo > 0.5)
    rows = [{f"{by}_a": lo, f"{by}_b": hi, "comparisons": n, "p_a_better": sp / n, "a_better_count": w}
            for (lo, hi), (n, sp, w) in agg.items() if n >= min_n]
    df = pd.DataFrame(rows, columns=[f"{by}_a", f"{by}_b", "comparisons", "p_a_better", "a_better_count"])
    df = df.sort_values("comparisons", ascending=False)
    return {"tool": "head-to-head", "by": by, "home_advantage_removed": h, "pairs": len(df),
            "cross_group_comparisons": int(df.comparisons.sum()) if len(df) else 0, "table": records(df)}


def compare_groupings(cd: CampaignData, groups: pd.DataFrame, cols: list[str]) -> dict:
    s = cd.scores.score.to_numpy()
    se2 = cd.scores.se.to_numpy() ** 2
    var_s = s.var(ddof=1)
    reliability = max(0.0, 1 - se2.mean() / var_s) if var_s > 0 else float("nan")
    rows = []
    for col in cols:
        g = cd.image_groups(groups.set_index("folio_id")[col])
        known = g != NONE
        x, gg = s[known], g[known]
        labs, inv = np.unique(gg, return_inverse=True)
        k, n = len(labs), len(x)
        if k < 2 or n <= k:
            rows.append({"grouping": col, "groups": int(k), "images": int(n), "eta2": None, "omega2": None,
                         "share_of_reliable_variance": None})
            continue
        means = np.bincount(inv, x) / np.bincount(inv)
        ss_t = ((x - x.mean()) ** 2).sum()
        ss_b = (np.bincount(inv) * (means - x.mean()) ** 2).sum()
        ms_w = (ss_t - ss_b) / (n - k)
        omega2 = (ss_b - (k - 1) * ms_w) / (ss_t + ms_w)
        rows.append({"grouping": col, "groups": int(k), "images": int(n),
                     "median_group_size": float(np.median(np.bincount(inv))),
                     "eta2": float(ss_b / ss_t), "omega2": float(omega2),
                     "share_of_reliable_variance": float(min(max(omega2, 0) / reliability, 1.0))
                     if reliability and reliability > 0 else None})
    df = pd.DataFrame(rows).sort_values("omega2", ascending=False, na_position="last")
    return {"tool": "compare-groupings", "images": cd.n, "score_reliability": reliability,
            "note": "omega2 corrects eta2 for the number of groups; share_of_reliable_variance divides by "
                    "score reliability (1 - mean SE^2 / score variance)", "table": records(df)}


def merge_candidates(cd: CampaignData, groups: pd.DataFrame, by: str, within: Optional[str] = None,
                     p_min: float = 0.2) -> dict:
    s = cd.scores.score.to_numpy()
    se_all = cd.scores.se.to_numpy()
    g = cd.image_groups(groups.set_index("folio_id")[by])
    parent = cd.image_groups(groups.set_index("folio_id")[within]) if within else np.array(["all"] * cd.n)
    rows = []
    for par in sorted(set(parent)):
        sel = parent == par
        labs = [x for x in sorted(set(g[sel])) if x != NONE]
        stats = []
        for lab in labs:
            m = sel & (g == lab)
            c = m / m.sum()
            stats.append((float(c @ s), lab, c, int(m.sum()), _sampling_var(s, se_all, m)))
        stats.sort(key=lambda x: (x[0], x[1]))
        for (ma, la, ca, na, va), (mb, lb, cb, nb, vb) in zip(stats, stats[1:]):
            v = ca - cb
            # are the NEIGHBORHOODS different, not just these sampled houses:
            # measurement covariance + each group's sampling variance
            se = math.sqrt(max(v @ cd.S @ v + va + vb, 1e-12))
            z = (mb - ma) / se
            p = _p_two_sided(z)
            rows.append({**({within: par} if within else {}), f"{by}_lower": la, f"{by}_higher": lb,
                         "images_lower": na, "images_higher": nb, "difference": mb - ma, "se": se,
                         "z": z, "p": p, "indistinguishable": p >= p_min})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("p", ascending=False)
    return {"tool": "merge-candidates", "by": by, "within": within, "p_min": p_min,
            "candidates": int(df.indistinguishable.sum()) if len(df) else 0, "table": records(df)}


def hierarchy(cd: CampaignData, groups: pd.DataFrame, levels: list[str], max_iter: int = 100) -> dict:
    """score_i = sum_k u[level k, group of i] + e_i, Gaussian priors with
    variance components (tau_k^2, tau_e^2) and residual sigma^2 by EM.
    Lower levels are nested in upper ones by key (region/neighborhood), so a
    neighborhood code reused in two regions stays two groups."""
    if not levels:
        raise AnalysisError("give at least one level")
    c, images, prompts, X, d, _, _ = design(cd.c, cd.pol)
    n, m = len(images), len(d)
    gs = groups.set_index("folio_id")
    fol = pd.Series(images).map(cd.folio_of)
    keys, Zs = [], []
    path = np.array([""] * n, dtype=object)
    for lev in levels:
        lab = fol.map(gs[lev]).map(lambda v: NONE if pd.isna(v) or str(v).strip() == "" else str(v)).to_numpy()
        path = np.array([f"{p}/{l}" if p else l for p, l in zip(path, lab)], dtype=object)
        uniq, inv = np.unique(path, return_inverse=True)
        Z = np.zeros((n, len(uniq)))
        Z[np.arange(n), inv] = 1
        keys.append(uniq)
        Zs.append(Z)
    Ximg, Xh = X[:, :n], X[:, n:]
    blocks = [Ximg @ Z for Z in Zs] + [Ximg, Xh]
    F = np.hstack(blocks)
    sizes = [b.shape[1] for b in blocks]
    starts = np.cumsum([0] + sizes)
    L = len(levels)
    tau2 = [1.0] * L + [1.0]
    sigma2 = 1.0
    FtF, Ftd = F.T @ F, F.T @ d
    for it in range(max_iter):
        P = np.concatenate([np.full(sizes[k], 1 / tau2[k]) for k in range(L + 1)] + [np.full(sizes[-1], 1e-6)])
        A = FtF / sigma2 + np.diag(P)
        Ainv = np.linalg.inv(A)
        beta = Ainv @ (Ftd / sigma2)
        new_tau = []
        for k in range(L + 1):
            a, b = starts[k], starts[k + 1]
            new_tau.append(max((beta[a:b] @ beta[a:b] + np.trace(Ainv[a:b, a:b])) / sizes[k], 1e-6))
        r = d - F @ beta
        new_sigma = max((r @ r + np.trace(FtF @ Ainv)) / m, 1e-2)
        delta = max(abs(new_sigma - sigma2) / sigma2, *(abs(x - y) / y for x, y in zip(new_tau, tau2)))
        tau2, sigma2 = new_tau, new_sigma
        if delta < 1e-5:
            break
    # final solve at converged components
    P = np.concatenate([np.full(sizes[k], 1 / tau2[k]) for k in range(L + 1)] + [np.full(sizes[-1], 1e-6)])
    Ainv = np.linalg.inv(FtF / sigma2 + np.diag(P))
    beta = Ainv @ (Ftd / sigma2)
    total_var = sum(tau2)
    comps = {**{f"tau_{lev}": math.sqrt(tau2[k]) for k, lev in enumerate(levels)},
             "tau_parcel": math.sqrt(tau2[L]), "sigma_residual": math.sqrt(sigma2)}
    shares = {**{lev: tau2[k] / total_var for k, lev in enumerate(levels)}, "parcel": tau2[L] / total_var}

    def cum(k, j):
        """Cumulative effect of group j at level k: its own effect + its ancestors'."""
        v = np.zeros(len(beta))
        name = keys[k][j]
        parts = name.split("/")
        for kk in range(k + 1):
            anc = "/".join(parts[: kk + 1])
            jj = int(np.searchsorted(keys[kk], anc))
            v[starts[kk] + jj] = 1
        return float(v @ beta), float(math.sqrt(max(v @ Ainv @ v, 0)))

    tables = {}
    for k, lev in enumerate(levels):
        rows = []
        cnt = Zs[k].sum(axis=0)
        for j, name in enumerate(keys[k]):
            eff, se = cum(k, j)
            parts = name.split("/")
            rows.append({**{levels[kk]: parts[kk] for kk in range(k + 1)}, "images": int(cnt[j]),
                         "own_effect": float(beta[starts[k] + j]), "effect": eff, "se": se})
        df = pd.DataFrame(rows).sort_values("effect", ascending=False)
        df.insert(0, "rank", range(1, len(df) + 1))
        tables[lev] = records(df)
    # parcels: total = all level effects + own deviation
    W = np.hstack([Zs[k] for k in range(L)] + [np.eye(n)])
    Wf = np.zeros((n, len(beta)))
    Wf[:, : starts[L + 1]] = W
    tot = Wf @ beta
    tot_se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Wf, Ainv, Wf), 0))
    par = pd.DataFrame({"photo_sha256": images, "folio_id": fol.to_numpy(), "score": tot, "se": tot_se,
                        "deviation": beta[starts[L]: starts[L + 1]], "group": path})
    par = par.sort_values("score", ascending=False)
    return {"tool": "hierarchy", "levels": levels, "images": n, "comparisons": m, "em_iterations": it + 1,
            "variance_components": comps, "variance_shares": shares,
            "home_advantage": {p: float(beta[starts[L + 1] + k]) for k, p in enumerate(prompts)},
            "tables": tables, "table": records(par.drop(columns=["photo_sha256"]))}


# -- report helpers ------------------------------------------------------------------------------

def write_outputs(result: dict, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out_dir / f"{stem}.csv"
    pd.DataFrame(result["table"]).to_csv(p, index=False)
    paths.append(p)
    for lev, rows in (result.get("tables") or {}).items():
        q = out_dir / f"{stem}_{lev}.csv"
        pd.DataFrame(rows).to_csv(q, index=False)
        paths.append(q)
    j = out_dir / f"{stem}.json"
    j.write_text(json.dumps(result, indent=2, default=_clean))
    paths.append(j)
    return paths


def text_report(result: dict, top: int = 15) -> str:
    meta = {k: v for k, v in result.items() if k not in ("table", "tables")}
    lines = [", ".join(f"{k}={_fmt(v)}" for k, v in meta.items() if not isinstance(v, dict))]
    for k, v in meta.items():
        if isinstance(v, dict):
            lines.append(f"{k}: " + ", ".join(f"{a}={_fmt(b)}" for a, b in v.items()))
    for lev, rows in (result.get("tables") or {}).items():
        lines.append(f"\n[{lev}] top {min(top, len(rows))} of {len(rows)}")
        lines.append(pd.DataFrame(rows).head(top).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    t = pd.DataFrame(result["table"])
    if len(t):
        lines.append(f"\n[table] top {min(top, len(t))} of {len(t)}")
        lines.append(t.head(top).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return "\n".join(lines)


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)
