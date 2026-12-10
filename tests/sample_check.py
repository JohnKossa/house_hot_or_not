"""Checks for the Stage A sampler: quotas, no duplicates, neighborhood cap,
grade x decade cell coverage. Run: python tests/sample_check.py  (no GPU).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotornot.design import sample_stage_a  # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    status = "ok" if cond else "FAIL"
    print(f"[{status:4s}] {name}")
    PASS += bool(cond)
    assert cond, name


def main():
    rng = np.random.default_rng(0)
    n = 20000
    yb = rng.integers(1950, 2025, n)
    gap = rng.choice([0, 3, 10, 22, 40], n, p=[0.35, 0.35, 0.15, 0.10, 0.05])
    seed = pd.DataFrame({
        "folio_id": [f"F{i:06d}" for i in range(n)],
        "grade_rank": rng.integers(2, 7, n).astype(float),
        "year_built": yb.astype(float),
        "effective_year": (yb + gap).astype(float),
        "ea_gap": gap.astype(float),
        "effective_age": (2026.0 - yb - gap),
        "nbhd_major_minor": [f"N{i % 400:03d}" for i in range(n)],
        "pct_good": rng.uniform(0.2, 1.0, n),
        "raised_proxy": rng.choice([0, 1], n, p=[0.97, 0.03]),
        "has_photo": False,
    })
    s = sample_stage_a(seed, band_counts=(150, 150, 250, 250, 100),
                       distress_n=50, raised_n=50, nbhd_cap=4, rng_seed=0)

    check("no duplicate folios", s.folio_id.duplicated().sum() == 0)
    vc = s.stratum.value_counts()
    check("gap-band quotas met", all(vc.get(k, 0) == v for k, v in
          [("gap0", 150), ("gap1-5", 150), ("gap6-15", 250), ("gap16-30", 250), ("gap31+", 100)]))
    check("distress and raised top-ups", vc.get("distress", 0) == 50 and vc.get("raised", 0) == 50)
    check("neighborhood cap respected", s.nbhd_major_minor.value_counts().max() <= 4)
    check("distress rows are distressed", (s[s.stratum == "distress"].pct_good < 0.40).all())
    check("raised rows are raised", (s[s.stratum == "raised"].raised_proxy == 1).all())
    check("grades span the range", set(s.grade_rank.unique()) == {2.0, 3.0, 4.0, 5.0, 6.0})
    cells = pd.Series(list(zip(s.grade_rank, (s.year_built // 10) * 10))).value_counts()
    check("most cells have >= 2 folios (within-cell pairs exist)", (cells >= 2).mean() > 0.7)
    check("FolioID column for pull_front_photos", (s.FolioID == s.folio_id).all())

    # quotas degrade gracefully when a band is smaller than its quota
    tiny = seed[seed.ea_gap != 40]
    s2 = sample_stage_a(tiny, band_counts=(10, 10, 10, 10, 50), distress_n=0, raised_n=0, rng_seed=1)
    check("short band yields what it has, no error", (s2.stratum == "gap31+").sum() == 0 and len(s2) == 40)

    print(f"\n{PASS} checks passed")


if __name__ == "__main__":
    main()
