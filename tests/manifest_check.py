"""Checks for the photo-date manifest: the seed loader's manifest merge and
photo-year age reference, plus (only where the research checkout
../decision_cv_model is present) column discovery and manifest merge in its
pull_front_photos.py. That script is a research tool for pulling county photos
over VPN; the program itself doesn't depend on it.
Run: python tests/manifest_check.py   (no GPU / VPN needed)
"""

import csv
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
try:                                       # optional research tool, not a dependency
    sys.path.insert(0, str(REPO.parent / "decision_cv_model"))
    from pull_front_photos import pick_date_column, update_manifest  # noqa: E402
    HAVE_PULL = True
except ImportError:
    HAVE_PULL = False

from hotornot.seed import load_seed  # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    status = "ok" if cond else "FAIL"
    print(f"[{status:4s}] {name}")
    PASS += bool(cond)
    assert cond, name


def write_manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["FolioID", "PhotoID", "PhotoDate"])
        for fid, (pid, date) in sorted(rows.items()):
            w.writerow([fid, pid, date])


def main():
    if not HAVE_PULL:
        print("(pull_front_photos not importable here -- ../decision_cv_model absent, or its own deps "
              "such as pyodbc not installed in this environment: skipping those checks)")
    else:
        pull_checks()
    seed_checks()
    print(f"\n{PASS} checks passed")


def pull_checks():
    # -- pick_date_column ------------------------------------------------------
    cols = [("PhotoID", "int"), ("CreateDate", "datetime"), ("PhotoDate", "datetime")]
    check("preference beats table order", pick_date_column(cols) == "PhotoDate")
    check("case-insensitive match", pick_date_column([("photodate", "DATETIME")]) == "photodate")
    check("fallback: first date-typed column",
          pick_date_column([("Photo", "image"), ("Foo", "datetime2"), ("Bar", "date")]) == "Foo")
    check("no date column -> None", pick_date_column([("PhotoID", "int")]) is None)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)

        # -- update_manifest (merge semantics) --------------------------------
        mpath = tmp / "photo_manifest.csv"
        n = update_manifest(mpath, {"F002": (11, "2019-05-01"), "F001": (10, "2021-07-15")})
        check("initial manifest rows", n == 2)
        n = update_manifest(mpath, {"F003": (12, "2024-02-20"), "F001": (99, "2025-01-01")})
        check("merge keeps old rows and updates overlaps", n == 3)
        with open(mpath, encoding="utf-8-sig", newline="") as f:
            rows = {r["FolioID"]: r for r in csv.DictReader(f)}
        check("updated row wins", rows["F001"]["PhotoDate"] == "2025-01-01"
              and rows["F001"]["PhotoID"] == "99")
        check("untouched row kept", rows["F002"]["PhotoDate"] == "2019-05-01")


def seed_checks():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        # the manifest as the pull script leaves it after the merge above
        mpath = tmp / "photo_manifest.csv"
        write_manifest(mpath, {"F001": (99, "2025-01-01"), "F002": (11, "2019-05-01"),
                               "F003": (12, "2024-02-20")})

        # -- load_seed merge ---------------------------------------------------
        seed_csv = tmp / "seed.csv"
        seed_csv.write_text(
            "FolioID,Quality,ActualYearBuilt,EffectiveYearBuilt,SeedPhotoDate,PctGood\n"
            "F001,4,2000,2005,,0.9\n"          # manifest date (2025) applies
            "F002,3,1990,1990,2018-06-01,0.8\n"  # manifest date (2019) wins over column
            "F003,5,2010,2012,,0.7\n"          # manifest date (2024) applies
            "F004,4,1980,1995,2020-03-01,0.6\n"  # column only (not in manifest)
            "F005,2,1970,1970,,0.5\n",           # no date anywhere -> as_of_year
            encoding="utf-8")
        cfg = {
            "columns": {"id": "FolioID", "neighborhood": "", "grade": "Quality",
                        "grade_order": [], "year_built": "ActualYearBuilt",
                        "effective_year": "EffectiveYearBuilt", "effective_age": "",
                        "photo_date": "SeedPhotoDate", "impcode": "", "impcode_keep": [],
                        "as_of_year": 2026, "extra": ["PctGood"]},
            "paths": {"seed_file": seed_csv, "photo_dir": tmp, "photo_manifest": mpath},
        }
        s = load_seed(cfg, hash_photos=False).set_index("folio_id")
        check("manifest fills a blank column", s.loc["F001", "photo_date"] == "2025-01-01")
        check("manifest wins over the seed column", s.loc["F002", "photo_date"] == "2019-05-01")
        check("seed column used when not in manifest", s.loc["F004", "photo_date"] == "2020-03-01")
        import pandas as pd
        check("no date -> missing, not a 'NaT' string", pd.isna(s.loc["F005", "photo_date"]))
        check("ages use the photo year (F002: 2019-1990)", s.loc["F002", "actual_age"] == 29)
        check("ages fall back to as_of_year (F005: 2026-1970)", s.loc["F005", "actual_age"] == 56)
        check("columns.extra carried through", s.loc["F003", "PctGood"] == 0.7)

        # no manifest file -> column/as_of behavior unchanged
        cfg["paths"]["photo_manifest"] = tmp / "missing.csv"
        s2 = load_seed(cfg, hash_photos=False).set_index("folio_id")
        check("missing manifest is skipped gracefully",
              pd.isna(s2.loc["F001", "photo_date"]) and s2.loc["F004", "photo_date"] == "2020-03-01")


if __name__ == "__main__":
    main()
