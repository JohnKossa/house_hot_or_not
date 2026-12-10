"""Connected comparison designs (the scheduler's bootstrap phase).

  1. sample images stratified by grade (one folio per image; shared photos once)
  2. bootstrap: a random r-regular graph (union of r random perfect matchings),
     re-drawn until it is connected and bridgeless (2-edge-connected). Random
     regular graphs with r >= 3 are expanders with high probability.
  3. top up with uniformly random new pairs until the mean degree is k
  4. random side per pair (one order each), then a fraction of pairs repeated
     in the swapped order: for position bias and order consistency

Output rows: first, second, source (bootstrap / random / swap), pair_id.
"""

from __future__ import annotations

import random

import pandas as pd

from .graph import bridges, components


def sample_images(seed: pd.DataFrame, n: int, min_per_grade: int = 20, rng_seed: int = 0) -> pd.DataFrame:
    """Stratified by grade: every grade gets at least `min_per_grade` (or all it
    has); the rest is allocated proportionally."""
    pool = seed[seed["has_photo"]].copy()
    if "photo_sha256" in pool:
        pool = pool.drop_duplicates("photo_sha256")
    if len(pool) <= n:
        return pool.reset_index(drop=True)
    g = pool["grade_rank"].fillna(-1)
    counts = g.value_counts()
    alloc = {k: min(c, min_per_grade) for k, c in counts.items()}
    rest = n - sum(alloc.values())
    spare = {k: counts[k] - alloc[k] for k in counts.index}
    tot = sum(spare.values())
    for k in counts.index:
        alloc[k] += int(round(rest * spare[k] / tot)) if tot else 0
    # fix rounding
    diff = n - sum(alloc.values())
    for k in sorted(counts.index, key=lambda k: -spare[k]):
        if diff == 0:
            break
        step = 1 if diff > 0 else -1
        if 0 <= alloc[k] + step <= counts[k]:
            alloc[k] += step
            diff -= step
    parts = [pool[g == k].sample(alloc[k], random_state=rng_seed) for k in counts.index if alloc[k] > 0]
    return pd.concat(parts).sample(frac=1, random_state=rng_seed).reset_index(drop=True)


GAP_BANDS = ((0, 0, "gap0"), (1, 5, "gap1-5"), (6, 15, "gap6-15"),
             (16, 30, "gap16-30"), (31, None, "gap31+"))


def sample_stage_a(seed: pd.DataFrame, band_counts=(150, 150, 250, 250, 100),
                   distress_n: int = 50, distress_below: float = 0.40,
                   raised_n: int = 50, nbhd_cap: int = 4,
                   grade_lo: float = 2, grade_hi: float = 6, rng_seed: int = 0) -> pd.DataFrame:
    """Stage A validity sample (SPEC finding 14): stratified on the renovation
    gap with the actively-assessed bands oversampled, plus distress (low
    percent good) and raised-home top-ups for the segment checks. Within each
    stratum, folios are drawn round-robin over grade x build-decade cells so
    within-cell pairs exist downstream, with a cap per neighborhood group for
    geographic spread. Photos are pulled AFTER sampling, so has_photo is not
    required here; `FolioID` is included for pull_front_photos --labels."""
    rng = random.Random(rng_seed)
    pool = seed.dropna(subset=["grade_rank", "year_built", "ea_gap"]).copy()
    pool = pool[(pool["grade_rank"] >= grade_lo) & (pool["grade_rank"] <= grade_hi)]
    nb_col = "nbhd_major_minor" if "nbhd_major_minor" in pool.columns else "neighborhood"
    nb_count: dict = {}
    chosen: dict = {}

    def take(cand: pd.DataFrame, quota: int, stratum: str) -> int:
        cand = cand[~cand["folio_id"].isin(chosen)]
        cand = cand.sample(frac=1, random_state=rng.randrange(2 ** 32))
        cell_key = list(zip(cand["grade_rank"], (cand["year_built"] // 10) * 10))
        cells = [list(g.itertuples(index=False))
                 for _, g in cand.groupby(pd.Series(cell_key, index=cand.index), sort=False)]
        rng.shuffle(cells)
        got = 0
        while got < quota and cells:
            for cell in cells:               # one folio per cell per sweep
                if got >= quota:
                    break
                while cell:
                    r = cell.pop()
                    nb = getattr(r, nb_col, None)
                    if nb_count.get(nb, 0) >= nbhd_cap:
                        continue             # neighborhood full; try the next row
                    chosen[r.folio_id] = stratum
                    nb_count[nb] = nb_count.get(nb, 0) + 1
                    got += 1
                    break
            cells = [c for c in cells if c]
        return got

    for (lo, hi, label), q in zip(GAP_BANDS, band_counts):
        m = pool["ea_gap"] >= lo if hi is None else pool["ea_gap"].between(lo, hi)
        take(pool[m], q, label)
    if distress_n and "pct_good" in pool.columns:
        pg = pd.to_numeric(pool["pct_good"], errors="coerce")
        take(pool[pg < distress_below], distress_n, "distress")
    if raised_n and "raised_proxy" in pool.columns:
        rp = pd.to_numeric(pool["raised_proxy"], errors="coerce")
        take(pool[rp == 1], raised_n, "raised")

    out = pool[pool["folio_id"].isin(chosen)].copy()
    out["stratum"] = out["folio_id"].map(chosen)
    out["FolioID"] = out["folio_id"]          # pull_front_photos reads this column
    return out.sample(frac=1, random_state=rng_seed).reset_index(drop=True)


def describe_stage_a(s: pd.DataFrame) -> str:
    cells = set(zip(s["grade_rank"], (s["year_built"] // 10) * 10))
    multi = pd.Series(list(zip(s["grade_rank"], (s["year_built"] // 10) * 10))).value_counts()
    nb_col = "nbhd_major_minor" if "nbhd_major_minor" in s.columns else "neighborhood"
    lines = [
        f"{len(s)} folios, {int(s['has_photo'].sum())} already have a photo on disk",
        "strata: " + ", ".join(f"{k} {v}" for k, v in s["stratum"].value_counts().items()),
        "grades: " + ", ".join(f"{k:g}:{v}" for k, v in s["grade_rank"].value_counts().sort_index().items()),
        f"grade x decade cells: {len(cells)} ({int((multi >= 2).sum())} with >= 2 folios, "
        f"largest {multi.max()})",
        f"neighborhood groups: {s[nb_col].nunique()}, max per group {s[nb_col].value_counts().max()}",
    ]
    if "pct_good" in s.columns:
        pg = pd.to_numeric(s["pct_good"], errors="coerce")
        lines.append(f"pct_good: median {pg.median():.2f}, 5th pct {pg.quantile(.05):.2f}, "
                     f"below 0.40: {(pg < 0.40).sum()}")
    lines.append(f"effective age: median {s.effective_age.median():.0f}, "
                 f"IQR {s.effective_age.quantile(.25):.0f}-{s.effective_age.quantile(.75):.0f}, "
                 f"range {s.effective_age.min():.0f}-{s.effective_age.max():.0f}")
    return "\n".join(lines)


def random_regular(n: int, r: int, rng: random.Random, max_tries: int = 200) -> list[tuple[int, int]]:
    if n % 2:
        raise ValueError("random_regular needs an even number of nodes")
    for _ in range(max_tries):
        edges, seen, ok = [], set(), True
        for _ in range(r):
            perm = list(range(n))
            for _ in range(50):
                rng.shuffle(perm)
                m = [(perm[2 * t], perm[2 * t + 1]) for t in range(n // 2)]
                if all(frozenset(e) not in seen for e in m):
                    break
            else:
                ok = False
                break
            for e in m:
                seen.add(frozenset(e))
            edges += m
        if not ok:
            continue
        if max(components(n, edges)) == 0 and not bridges(n, edges):
            return edges
    raise RuntimeError("could not draw a connected, bridgeless regular graph")


def build_design(images: pd.DataFrame, k: float = 8, r: int = 3, swap_frac: float = 0.10,
                 rng_seed: int = 0) -> pd.DataFrame:
    rng = random.Random(rng_seed)
    ids = images["folio_id"].tolist()
    n = len(ids)
    if n % 2:
        ids, n = ids[:-1], n - 1
    edges = random_regular(n, r, rng)
    src = ["bootstrap"] * len(edges)
    seen = {frozenset(e) for e in edges}
    target = int(round(n * k / 2))
    while len(edges) < target:
        i, j = rng.sample(range(n), 2)
        if frozenset((i, j)) in seen:
            continue
        seen.add(frozenset((i, j)))
        edges.append((i, j))
        src.append("random")
    rows = []
    for pid, ((i, j), s) in enumerate(zip(edges, src)):
        if rng.random() < 0.5:
            i, j = j, i
        rows.append({"pair_id": pid, "first": ids[i], "second": ids[j], "source": s})
    swaps = rng.sample(rows, int(round(swap_frac * len(rows))))
    rows += [{"pair_id": x["pair_id"], "first": x["second"], "second": x["first"], "source": "swap"}
             for x in swaps]
    df = pd.DataFrame(rows)
    # interleave so an interrupted run still has a connected, balanced prefix:
    # bootstrap first (connectivity), then random and swaps shuffled together
    boot = df[df.source == "bootstrap"].sample(frac=1, random_state=rng_seed)
    rest = df[df.source != "bootstrap"].sample(frac=1, random_state=rng_seed)
    return pd.concat([boot, rest]).reset_index(drop=True)


def describe_design(design: pd.DataFrame, images: pd.DataFrame) -> str:
    ids = sorted(set(design["first"]) | set(design["second"]))
    idx = {f: t for t, f in enumerate(ids)}
    uniq = design.drop_duplicates("pair_id")
    edges = [(idx[a], idx[b]) for a, b in zip(uniq["first"], uniq["second"])]
    deg = pd.Series([0] * len(ids))
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    comps = components(len(ids), edges)
    g = images.set_index("folio_id").reindex(ids)["grade"].value_counts().sort_index()
    return (f"{len(ids)} images, {len(uniq)} unique pairs, {len(design)} calls "
            f"({(design.source == 'swap').sum()} swapped repeats)\n"
            f"degree: mean {deg.mean():.1f}, min {deg.min()}, max {deg.max()}; "
            f"components {max(comps) + 1}; bridges {len(bridges(len(ids), edges))}; "
            f"independent cycles {len(edges) - len(ids) + max(comps) + 1}\n"
            f"grades: " + ", ".join(f"{k}:{v}" for k, v in g.items()) + "\n"
            f"sources: " + ", ".join(f"{k} {v}" for k, v in design.source.value_counts().items()))
