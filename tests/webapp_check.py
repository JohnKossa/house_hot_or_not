"""Checks for hotornot.webapp (API + wizard), no GPU and no network.
Run: python tests/webapp_check.py

1. security: page and API need the launch token; foreign Host headers refused
2. machine/settings/scales endpoints; folder browser
3. wizard: photo scan reports problems; CAMA columns guessed; a coded grade
   column asks for an order; the mapping then validates
4. create: background job writes campaign.toml and initializes the campaign
5. dashboard endpoints on it (after importing simulated comparisons): status,
   scores, grouping columns, analysis, control; start/selftest refusals
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from analysis_check import build  # noqa: E402
from hotornot.campaign import import_judgments, store_for  # noqa: E402
from hotornot.runtime import heartbeat_path  # noqa: E402
from hotornot.webapp import create_app  # noqa: E402

TOKEN = "test-token-123"


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0


def wait_job(c, j, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = c.get(f"/api/jobs/{j['id']}").json()
        if v["state"] != "running":
            return v
        time.sleep(0.2)
    return {"state": "timeout"}


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        src_dir, *_ = build(tmp)                 # simulated campaign with 599 comparisons (source for import)
        photos = src_dir / "photos"
        (photos / "notes.txt").write_text("x")
        (photos / "bad name.jpg").write_bytes(b"x")
        root = tmp / "campaigns"
        app = create_app(root, TOKEN, allowed_hosts={"testserver"})
        c = TestClient(app)
        c.headers.update({"X-Hotornot-Token": TOKEN})

        print("1. security")
        bare = TestClient(app)
        ok(bare.get("/").status_code == 401, "page without the launch token: 401")
        r = bare.get(f"/?t={TOKEN}")
        ok(r.status_code == 200 and TOKEN in r.text and "__HOTORNOT_TOKEN__" not in r.text, "page with token: served, token injected")
        ok(r.headers.get("x-frame-options") == "DENY", "page can't be framed")
        ok(bare.get("/api/campaigns").status_code == 401, "API without token header: 401")
        ok(bare.get("/api/campaigns", headers={"X-Hotornot-Token": "nope"}).status_code == 401, "API with wrong token: 401")
        ok(c.get("/api/campaigns", headers={"host": "evil.example:8765"}).status_code == 403, "foreign Host header: 403")

        print("2. machine, settings, folders")
        s = c.get("/api/settings").json()
        ok("standard" in s["profiles"] and s["root"] == str(root.resolve()), "settings")
        sc = c.get("/api/scales").json()
        ok(any(x["name"] == "condition" for x in sc["scales"]) and sc["screens"], "scales + screens listed")
        ok(not any(x["name"].endswith("_neg") for x in sc["scales"]), "wording variants hidden from the wizard")
        d = c.get("/api/doctor").json()
        ok("profiles" in d and "recommendation" in d, "doctor")
        fs = c.get("/api/fs", params={"path": str(photos)}).json()
        ok(fs["photos"] == 127 and fs["path"] == str(photos), f"folder browser counts photos ({fs['photos']})")
        ok(c.get("/api/fs", params={"path": str(tmp / "nope")}).status_code == 400, "missing folder: clear 400")

        print("3. wizard checks")
        scan = c.post("/api/wizard/photos", json={"path": str(photos)}).json()
        ok(scan["photos"] == 127 and scan["issues"]["not_a_photo"]["count"] == 1
           and scan["issues"]["bad_name"]["count"] == 1 and scan["issues"]["unreadable_in_sample"]["count"] == 1,
           "photo scan: 127 photos, flags the non-photo, the bad name, the unreadable file")
        ids = sorted(p.stem for p in photos.glob("P*.jpg"))
        seed = pd.DataFrame({"FolioID": ids, "QualityGrade": [["D", "C", "B", "A"][k % 4] for k in range(len(ids))],
                             "YearBuilt": [1960 + k % 40 for k in range(len(ids))],
                             "EffYrBlt": [1980 + (k * 7) % 40 for k in range(len(ids))],
                             "NBHD": [f"N{k % 6}" for k in range(len(ids))], "Style": [["Ranch", "Colonial"][k % 2] for k in range(len(ids))]})
        seed_csv = tmp / "extract.csv"
        seed.to_csv(seed_csv, index=False)
        cols = c.post("/api/wizard/cama-columns", json={"path": str(seed_csv)}).json()
        g = cols["guesses"]
        ok(g.get("id") == "FolioID" and g.get("grade") == "QualityGrade" and g.get("year_built") == "YearBuilt"
           and g.get("effective_year") == "EffYrBlt" and g.get("neighborhood") == "NBHD", f"column guesses {g}")
        mapping = {**g, "extra": ["Style"]}
        chk = c.post("/api/wizard/cama-check", json={"path": str(seed_csv), "columns": mapping, "photos": str(photos)}).json()
        ok(not chk["ok"] and chk.get("needs_grade_order") and set(chk["grade_values"]) == {"A", "B", "C", "D"},
           "coded grades: asks for their order and lists the values")
        mapping["grade_order"] = ["D", "C", "B", "A"]
        chk = c.post("/api/wizard/cama-check", json={"path": str(seed_csv), "columns": mapping, "photos": str(photos)}).json()
        ok(chk["ok"] and chk["photos_matched"] == 126 and chk["cells_possible"] and len(chk["grades"]) == 4,
           f"with the order: validates, 126 photos matched")

        print("4. create")
        spec = {"name": "web1", "photos": str(photos), "seed": str(seed_csv), "columns": mapping, "profile": "standard",
                "scale": "condition", "screen": "", "sample": 0, "max_gpu_hours": 2}
        ok(c.post("/api/wizard/create", json={**spec, "name": "../x"}).status_code == 400, "bad name refused")
        j = c.post("/api/wizard/create", json=spec).json()
        v = wait_job(c, j)
        ok(v["state"] == "done" and v["result"]["photos"] == 126 and v["result"]["mode"] == "cama",
           f"create job done: {v.get('result', {}).get('photos')} photos, mode {v.get('result', {}).get('mode')}"
           + (f" ERROR {v.get('error')}" if v.get("error") else ""))
        toml = (root / "web1" / "campaign.toml").read_text(encoding="utf-8")
        ok('grade_order = ["D", "C", "B", "A"]' in toml and "max_gpu_hours  = 2.0" in toml and str(photos).replace("\\", "\\\\") in toml,
           "campaign.toml written with the mapping, budget and absolute photo path")
        ok(c.post("/api/wizard/create", json=spec).status_code == 400, "same name twice refused")
        lst = c.get("/api/campaigns").json()["campaigns"]
        ok(lst and lst[0]["campaign"] == "web1" and lst[0]["state"] == "never run", "listed, never run")

        print("5. dashboard")
        n = import_judgments(root / "web1", src_dir / "store.sqlite", None, log=lambda *a, **k: None)["imported"]
        st = c.get("/api/campaigns/web1").json()
        ok(st["photos"] == 126 and st["init_report"] and st["active_pid"] is None, "status with setup report")
        top = c.get("/api/campaigns/web1/scores", params={"limit": 5}).json()
        ok(len(top["rows"]) == 5 and top["parcels_total"] == 126, f"scores after importing {n} comparisons")
        cl = c.get("/api/campaigns/web1/columns").json()["columns"]
        ok("neighborhood" in cl and "Style" in cl, f"grouping columns from the extract {cl}")
        an = c.post("/api/campaigns/web1/analyze", json={"tool": "groups", "by": "Style"}).json()
        ok(an.get("groups") == 2, "analysis by an extra column")
        hy = c.post("/api/campaigns/web1/analyze", json={"tool": "hierarchy", "levels": "neighborhood,Style"}).json()
        ok("tables" in hy and len(hy["tables"]["neighborhood"]) == 6, "hierarchy analysis")
        bad = c.post("/api/campaigns/web1/analyze", json={"tool": "groups", "by": "nope"})
        ok(bad.status_code == 400 and "available" in bad.json()["error"], "unknown column: 400 with the available ones")
        ctl = c.post("/api/campaigns/web1/control", json={"command": "pause", "release_gpu": True}).json()
        ok(ctl["runner_pid"] is None and "no run is active" in ctl["note"], "control with no run: says so")
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            heartbeat_path(store_for(root / "web1"), "web1").write_text(json.dumps({"state": "running", "pid": holder.pid}))
            r = c.post("/api/campaigns/web1/start", json={})
            ok(r.status_code == 400 and "already running" in r.json()["error"], "start refused while a run holds the campaign")
            r = c.post("/api/selftest", json={"profile": "standard"})
            ok(r.status_code == 400, f"selftest refused: {r.json()['error']}")
        finally:
            holder.kill()
            holder.wait()
        print("6. download all scores")
        r = c.get("/api/campaigns/web1/scores.csv")
        ok(r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
           and "attachment" in r.headers.get("content-disposition", ""), "CSV served as a download")
        ok(r.content.startswith(b"\xef\xbb\xbf"), "UTF-8 with BOM (opens cleanly in Excel)")
        import io
        df = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig", dtype={"parcel_id": str})
        ok(len(df) == 126 and df.parcel_id.is_unique, f"one row per parcel ({len(df)})")
        ranked = df[df.status == "ranked"]
        ok(len(ranked) == 120 and (df.status == "not comparable yet").sum() == 6 and df["rank"].isna().sum() == 6,
           "120 ranked; the 6-photo island is 'not comparable yet' with no rank")
        ok(ranked["rank"].min() == 1 and ranked.sort_values("rank").score.is_monotonic_decreasing,
           "rank 1 = highest score, ranks follow the scores")
        ok({"grade", "year_built", "neighborhood", "Style", "photo_file", "se", "percentile"} <= set(df.columns),
           "CAMA columns, extra column, photo file, SE and percentile included")
        ok(bare.get("/api/campaigns/web1/scores.csv").status_code == 401, "CSV needs the token too")
        from hotornot.probe_cli import main as cli
        out_csv = tmp / "exported.csv"
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()) as so, contextlib.redirect_stderr(io.StringIO()):
            rc = cli(["campaign-scores", str(root / "web1"), "--out", str(out_csv), "--json"])
        res = json.loads(so.getvalue())
        same = pd.read_csv(out_csv, encoding="utf-8-sig", dtype={"parcel_id": str})
        ok(rc == 0 and res["ranked"] == 120 and len(same) == 126 and same.equals(df),
           "campaign-scores command writes the same file")

        ok(c.get("/api/jobs/nope").status_code == 400, "unknown job: 400")
        ok(c.get("/api/campaigns/zzz").status_code == 400, "unknown campaign: 400")

    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    return 1 if ok.failed else 0


if __name__ == "__main__":
    sys.exit(main())
