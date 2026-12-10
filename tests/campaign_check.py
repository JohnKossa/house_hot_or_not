"""Checks for hotornot.campaign (init + run). Run: python tests/campaign_check.py  (no GPU)

1. photos-only init: every kind of photo problem is reported, not silently dropped
2. CAMA init: matchmaking cells + warm start from the extract; photos missing from it reported
3. re-init is idempotent; a changed profile (a different judge) is refused
4. sample: a subset is drawn and registered
5. run end to end with the simulated judge, then status/control through the CLI
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from hotornot.campaign import CampaignError, init_campaign, new_campaign, run_campaign, store_for  # noqa: E402
from hotornot.probe_cli import main as cli  # noqa: E402
from hotornot.runtime import campaign_photos, load_spec, usage  # noqa: E402
from runtime_check import SimCaller, SimScreener  # noqa: E402


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0
quiet = lambda *a, **k: None


def make_dir(tmp: Path, name: str, n: int = 30, seed: bool = False, sample: int = 0) -> Path:
    d = tmp / name
    new_campaign(d)
    ph = d / "photos"
    for k in range(n):
        Image.new("RGB", (64, 48), ((k * 37) % 255, (k * 91) % 255, (k * 53) % 255)).save(ph / f"P{k:04d}.jpg")
    Image.open(ph / "P0003.jpg").save(ph / "P0100.jpg")            # same image as P0003, different parcel
    Image.new("RGB", (64, 48), (1, 2, 3)).save(ph / "bad name.jpg")
    (ph / "P9999.jpg").write_bytes(b"not an image at all")
    Image.new("RGB", (64, 48), (9, 9, 9)).save(ph / "P0001.png")   # second photo for P0001
    (ph / "notes.txt").write_text("hi")
    toml = (d / "campaign.toml").read_text()
    if seed:
        rows = [{"FolioID": f"P{k:04d}", "Grade": 2 + k % 4, "YearBuilt": 1950 + (k % 5) * 10,
                 "EffYear": 1970 + (k % 5) * 10} for k in range(n - 2)]       # P0028, P0029 missing
        rows += [{"FolioID": "Z0001", "Grade": 3, "YearBuilt": 1990, "EffYear": 1995}]   # no photo
        pd.DataFrame(rows).to_csv(d / "seed.csv", index=False)
        toml = toml.replace('seed     = ""', 'seed     = "seed.csv"')
        toml = toml.replace('grade          = ""', 'grade          = "Grade"')
        toml = toml.replace('year_built     = ""', 'year_built     = "YearBuilt"')
        toml = toml.replace('effective_year = ""', 'effective_year = "EffYear"')
    if sample:
        toml = toml.replace("sample   = 0", f"sample   = {sample}")
    (d / "campaign.toml").write_text(toml)
    return d


def issues(d):
    return pd.read_csv(d / "outputs" / "photo_issues.csv").issue.fillna("")


def check_photos_only(tmp):
    print("1. photos-only init")
    d = make_dir(tmp, "nocama")
    out = init_campaign(d, log=quiet)
    iss = issues(d)
    ok(out["mode"] == "photos-only", "mode photos-only")
    ok(out["photos"] == 31, f"31 photos registered (30 + the duplicate-image parcel): {out['photos']}")
    for needle, what in (("parcel id", "bad file name"), ("unreadable", "corrupt file"),
                         ("second photo", "second photo for a parcel"), ("not a photo", "non-photo file"),
                         ("same image", "duplicate image across parcels")):
        ok(iss.str.contains(needle).any(), f"reported: {what}")
    ok((d / "outputs" / "init_report.txt").exists(), "init report written")
    cp = campaign_photos(store_for(d), "nocama")
    ok(cp.cell.isna().all(), "no matchmaking cells without CAMA")
    spec = load_spec(store_for(d), "nocama")
    ok(spec.judge_id == "Qwen/Qwen2.5-VL-7B-Instruct@4bit" and spec.max_pixels == 1003520,
       f"standard profile pinned: {spec.judge_id}, {spec.max_pixels}")
    return d


def check_cama(tmp):
    print("2. CAMA init")
    d = make_dir(tmp, "cama", seed=True)
    out = init_campaign(d, log=quiet)
    cp = campaign_photos(store_for(d), "cama")
    ok(out["mode"] == "cama", "mode CAMA-seeded")
    ok(cp.cell.notna().sum() == 28, f"28 photos with a cell ({cp.cell.notna().sum()})")
    ok(cp.warm.notna().sum() == 28, "warm start from grade")
    ok(issues(d).str.contains("no row in the CAMA extract").sum() == 3,
       "photos missing from the extract reported (P0028, P0029, P0100)")
    snap = store_for(d).conn.execute("SELECT count(*) FROM seed_rows").fetchone()[0]
    ok(snap == 29, f"seed snapshot stored ({snap} rows)")


def check_reinit(tmp, d):
    print("3. re-init and pinning")
    out = init_campaign(d, log=quiet)
    ok(out["added"] == 0 and out["photos"] == 31, "re-init adds nothing")
    t = (d / "campaign.toml").read_text()
    (d / "campaign.toml").write_text(t.replace('profile = "standard"', 'profile = "small"'))
    try:
        init_campaign(d, log=quiet)
        ok(False, "profile change refused")
    except CampaignError as e:
        ok("pinned" in str(e), "profile change refused (a different model is a different judge)")
    (d / "campaign.toml").write_text(t)


def check_sample(tmp):
    print("4. sample")
    d = make_dir(tmp, "sampled", seed=True, sample=12)
    out = init_campaign(d, log=quiet)
    ok(out["photos"] == 12, f"12 photos drawn ({out['photos']})")


def check_run(tmp, d):
    print("5. run end to end (simulated judge), status and control via the CLI")
    store = store_for(d)
    spec = load_spec(store, "nocama")
    reason = run_campaign(d, caller=SimCaller(store, spec), screener=SimScreener(store, spec),
                          max_calls=60, log=quiet)
    u = usage(store, load_spec(store, "nocama"))
    ok(reason == "budget_calls" and u["pair_calls"] == 60 and u["screen_calls"] == 30,
       f"ran to budget: {reason}, {u['pair_calls']} pair calls, {u['screen_calls']} screens (30 unique images)")
    ok(load_spec(store, "nocama").max_calls == 60, "budget override saved as a spec version")
    ok(cli(["campaign-status", str(d)]) == 0, "campaign-status <dir>")
    ok(cli(["campaign-control", str(d), "pause"]) == 0, "campaign-control <dir> pause")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        d = check_photos_only(tmp)
        check_cama(tmp)
        check_reinit(tmp, d)
        check_sample(tmp)
        check_run(tmp, d)
    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    sys.exit(1 if ok.failed else 0)
