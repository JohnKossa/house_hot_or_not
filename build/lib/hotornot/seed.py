"""Seed loading (configurable columns) and pilot pair construction.

Normalized seed columns:
  folio_id, neighborhood, grade, grade_rank, year_built, effective_year,
  actual_age, effective_age, ea_gap, photo_date, has_photo  (+ impcode)

  actual_age    = ref_year - year_built
  effective_age = ref_year - effective_year       (lower = better condition)
  ea_gap        = effective_year - year_built      (upkeep / renovation beyond age)
  ref_year      = photo year if photo_date is known, else as_of_year (or this year)

Photo dates come from the seed column (columns.photo_date) and/or the photo
pull's manifest ([paths].photo_manifest, written by decision_cv_model's
pull_front_photos.py). The manifest describes the photo actually on disk, so
where both exist the manifest wins.

Pilot pair kinds (one file, judged on every scale):
  <scale>_gap      label differs by at least min_gap -> expected_<scale> set
  <scale>_control  label (nearly) equal              -> position-bias / noise
  crossed          high grade + poor condition vs low grade + good condition:
                   quality should pick one side, condition the other
  condition_same_age  similar actual age, different effective age: upkeep, not newness
"""

from __future__ import annotations

import random
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def load_seed(cfg: dict, hash_photos: bool = True) -> pd.DataFrame:
    cols, paths = cfg["columns"], cfg["paths"]
    src = paths["seed_file"]
    # codes are text: a numeric-looking neighborhood (91010) must not become "91010.0"
    text_cols = {cols[k]: str for k in ("id", "neighborhood") if cols.get(k)}
    raw = pd.read_csv(src, encoding="utf-8-sig", dtype=text_cols, low_memory=False)

    def col(key):
        name = cols.get(key) or ""
        if not name:
            return None
        if name not in raw.columns:
            raise KeyError(f"columns.{key} = {name!r} not in {Path(src).name}. "
                           f"Available: {', '.join(raw.columns)}")
        return raw[name]

    out = pd.DataFrame({"folio_id": col("id").astype(str).str.strip()})
    nb = col("neighborhood")
    out["neighborhood"] = nb.astype(str).str.strip() if nb is not None else None

    g = col("grade")
    if g is not None:
        out["grade"] = g.astype(str).str.strip()
        order = list(cols.get("grade_order") or [])
        if order:
            rank = {str(v): i for i, v in enumerate(order)}
            out["grade_rank"] = out["grade"].map(rank)
            unknown = sorted(set(out["grade"]) - set(rank) - {"nan"})
            if unknown:
                print(f"warning: grades not in grade_order (left unranked): {unknown[:20]}")
        else:
            num = pd.to_numeric(g, errors="coerce")
            if num.notna().sum() < 0.5 * g.notna().sum():
                raise ValueError("Grade isn't numeric; set columns.grade_order. Values seen: "
                                 + ", ".join(map(str, g.dropna().unique()[:30])))
            out["grade_rank"] = num
            out["grade"] = num.map(lambda v: "" if pd.isna(v) else f"{v:g}")
    else:
        out["grade"], out["grade_rank"] = None, np.nan

    pdate = col("photo_date")
    photo_dt = (pd.to_datetime(pdate, errors="coerce")
                if pdate is not None else pd.Series(pd.NaT, index=out.index))
    manifest = paths.get("photo_manifest")
    if manifest and Path(manifest).exists():
        m = pd.read_csv(manifest, dtype={"FolioID": str}).drop_duplicates("FolioID")
        mdate = pd.to_datetime(m.set_index("FolioID")["PhotoDate"], errors="coerce")
        mapped = out["folio_id"].map(mdate)
        # the manifest describes the photo actually on disk, so it wins
        photo_dt = mapped.where(mapped.notna(), photo_dt)
    out["photo_date"] = [d.date().isoformat() if pd.notna(d) else None for d in photo_dt]
    as_of = int(cols.get("as_of_year") or 0) or date.today().year
    ref_year = photo_dt.dt.year.fillna(as_of)

    yb = col("year_built")
    out["year_built"] = pd.to_numeric(yb, errors="coerce") if yb is not None else np.nan
    ey, ea = col("effective_year"), col("effective_age")
    if ey is not None:
        out["effective_year"] = pd.to_numeric(ey, errors="coerce")
    elif ea is not None:
        out["effective_year"] = ref_year - pd.to_numeric(ea, errors="coerce")
    else:
        out["effective_year"] = np.nan
    out["actual_age"] = ref_year - out["year_built"]
    out["effective_age"] = ref_year - out["effective_year"]
    out["ea_gap"] = out["effective_year"] - out["year_built"]

    for name in list(cols.get("extra") or []):   # carried through as-is
        if name not in raw.columns:
            raise KeyError(f"columns.extra entry {name!r} not in {Path(src).name}. "
                           f"Available: {', '.join(raw.columns)}")
        if name not in out.columns:
            out[name] = raw[name]

    imp = col("impcode")
    if imp is not None:
        out["impcode"] = imp.astype(str).str.strip()
        keep = list(cols.get("impcode_keep") or [])
        if keep:
            out = out[out["impcode"].isin(keep)]

    n0 = len(out)
    out = out.drop_duplicates("folio_id", keep="first").reset_index(drop=True)
    if len(out) < n0:
        print(f"note: {n0 - len(out)} duplicate folio rows dropped (kept first building)")

    photo_dir = Path(paths["photo_dir"])
    out["has_photo"] = out["folio_id"].map(lambda f: (photo_dir / f"{f}.jpg").exists())
    if hash_photos:
        from .store import sha256_file
        out["photo_sha256"] = [sha256_file(photo_dir / f"{f}.jpg") if h else None
                               for f, h in zip(out["folio_id"], out["has_photo"])]
        out["photo_shared_by"] = out.groupby("photo_sha256")["folio_id"].transform("count")
    return out


def describe_seed(seed: pd.DataFrame) -> str:
    lines = [f"{len(seed)} folios, {int(seed['has_photo'].sum())} with a front photo"]
    if "photo_shared_by" in seed:
        shared = seed[seed["photo_shared_by"] > 1]
        if len(shared):
            lines.append(f"shared photos: {shared['photo_sha256'].nunique()} images are attached to "
                         f"{len(shared)} folios (e.g. duplex halves); same-image pairs are skipped")
    if seed["neighborhood"].notna().any():
        lines.append(f"neighborhoods: {seed['neighborhood'].nunique()}")
    if seed["grade_rank"].notna().any():
        vc = seed.loc[seed.has_photo, "grade"].value_counts().sort_index()
        lines.append("grade (with photo): " + ", ".join(f"{k}:{v}" for k, v in vc.items()))
    for c in ("actual_age", "effective_age", "ea_gap"):
        s = seed.loc[seed.has_photo, c].dropna()
        if len(s):
            lines.append(f"{c:14s} median {s.median():.0f}, IQR {s.quantile(.25):.0f}-{s.quantile(.75):.0f}, "
                         f"range {s.min():.0f}-{s.max():.0f}")
    if seed["grade_rank"].notna().any() and seed["effective_age"].notna().any():
        r = seed[["grade_rank", "effective_age"]].corr(method="spearman").iloc[0, 1]
        lines.append(f"Spearman(grade_rank, effective_age) = {r:+.2f}")
    return "\n".join(lines)


# -- pair builders ------------------------------------------------------------------


def _draw_pairs(pool: pd.DataFrame, n: int, accept, rng: random.Random, seen: set, max_tries=200):
    ids = pool["folio_id"].tolist()
    rows = pool.set_index("folio_id")
    out, tries = [], 0
    while len(out) < n and tries < n * max_tries and len(ids) >= 2:
        tries += 1
        a, b = rng.sample(ids, 2)
        key = frozenset((a, b))
        if key in seen or not accept(rows.loc[a], rows.loc[b]):
            continue
        if "photo_sha256" in rows and rows.loc[a, "photo_sha256"] == rows.loc[b, "photo_sha256"]:
            continue  # same image on both sides tells us nothing
        seen.add(key)
        out.append((a, b))
    return out


def _better(ra, rb, label, higher_is_better) -> str:
    va, vb = ra[label], rb[label]
    return "a" if (va > vb) == higher_is_better else "b"


def _split(s: pd.Series, q: float):
    lo_t, hi_t = s.quantile(q), s.quantile(1 - q)
    if lo_t >= hi_t:  # discrete scale, e.g. most grades are 4: use strict sides of the median
        m = s.median()
        return s < m, s > m
    return s <= lo_t, s >= hi_t


def build_pilot_pairs(seed: pd.DataFrame, scales: dict, pilot: dict) -> pd.DataFrame:
    # Variants (reverse-keyed wordings etc.) reuse their family's pairs, so the
    # pair set doesn't change when variants are added.
    scales = {n: sc for n, sc in scales.items() if not getattr(sc, "is_variant", False)}
    rng = random.Random(pilot.get("seed", 0))
    pool = seed[seed["has_photo"]].copy()
    seen: set = set()
    rows: list[dict] = []
    exp_cols = [f"expected_{name}" for name in scales]

    def add(pairs, kind, expected: dict):
        for a, b in pairs:
            if rng.random() < 0.5:  # randomize which house is "a"
                a, b = b, a
            ra, rb = pool.set_index("folio_id").loc[a], pool.set_index("folio_id").loc[b]
            row = {"a": a, "b": b, "kind": kind, **{c: "" for c in exp_cols}}
            for name, fn in expected.items():
                row[f"expected_{name}"] = fn(ra, rb)
            rows.append(row)

    tol = {"grade_rank": 0.0, "effective_age": pilot.get("control_ea_tol", 3)}
    min_gap = {"grade_rank": pilot.get("min_grade_gap", 2), "effective_age": pilot.get("min_ea_gap", 15)}

    for name, sc in scales.items():
        lab = sc.label
        if not lab or lab not in pool or pool[lab].notna().sum() < 2:
            continue
        p = pool[pool[lab].notna()]
        gap = min_gap.get(lab, p[lab].std())
        t = tol.get(lab, 0.1 * p[lab].std())
        add(_draw_pairs(p, pilot.get("n_gap", 50), lambda x, y: abs(x[lab] - y[lab]) >= gap, rng, seen),
            f"{name}_gap", {name: (lambda ra, rb, lab=lab, h=sc.higher_is_better: _better(ra, rb, lab, h))})
        add(_draw_pairs(p, pilot.get("n_controls", 20), lambda x, y: abs(x[lab] - y[lab]) <= t, rng, seen),
            f"{name}_control", {})

    if "quality" in scales and "condition" in scales:
        q, c = scales["quality"], scales["condition"]
        p = pool[pool[q.label].notna() & pool[c.label].notna()]
        if len(p) > 10:
            q_lo, q_hi = _split(p[q.label], 1 / 3)
            c_lo, c_hi = _split(p[c.label], 1 / 3)
            c_good, c_bad = (c_hi, c_lo) if c.higher_is_better else (c_lo, c_hi)
            q_good, q_bad = (q_hi, q_lo) if q.higher_is_better else (q_lo, q_hi)
            x_ids = set(p.loc[q_good & c_bad, "folio_id"])   # fancy but worn
            y_ids = set(p.loc[q_bad & c_good, "folio_id"])   # plain but kept up
            crossed = _draw_pairs(p[p.folio_id.isin(x_ids | y_ids)], pilot.get("n_crossed", 30),
                                  lambda r1, r2: (r1.name in x_ids) != (r2.name in x_ids), rng, seen)
            add(crossed, "crossed", {
                "quality": lambda ra, rb: "a" if ra.name in x_ids else "b",
                "condition": lambda ra, rb: "a" if ra.name in y_ids else "b",
            })
            print(f"crossed pools: fancy-but-worn {len(x_ids)}, plain-but-kept-up {len(y_ids)}")

        if "actual_age" in p and p["actual_age"].notna().any():
            age_tol, gap = pilot.get("same_age_tol", 5), pilot.get("min_ea_gap", 15)
            same_age = _draw_pairs(
                p[p.actual_age.notna()], pilot.get("n_same_age", 25),
                lambda x, y: abs(x.actual_age - y.actual_age) <= age_tol
                and abs(x[c.label] - y[c.label]) >= gap, rng, seen)
            add(same_age, "condition_same_age",
                {"condition": lambda ra, rb: _better(ra, rb, c.label, c.higher_is_better)})

    df = pd.DataFrame(rows, columns=["a", "b", "kind", *exp_cols])
    return df.sample(frac=1, random_state=pilot.get("seed", 0)).reset_index(drop=True)
