"""Checks for hotornot.mcp_server. Run: python tests/mcp_check.py  (no GPU)

1. tool groups: start tools hidden unless --allow-start; read tools marked read-only
2. read tools on a simulated campaign: list, status, scores, analyze
3. scoping: no path escapes (campaign names, groups_file); clear errors
4. control tools log a command; refused/handled when no run is active
5. start tools: init + import into a second campaign; start_run refuses while
   another live process holds the campaign (no GPU run is started here)
6. over real stdio (as an LLM host runs it): handshake, list tools, call one
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from mcp import Client, StdioServerParameters  # noqa: E402

from analysis_check import build  # noqa: E402
from hotornot.campaign import new_campaign  # noqa: E402
from hotornot.mcp_server import build_server  # noqa: E402
from hotornot.runtime import heartbeat_path, load_spec  # noqa: E402

READ_TOOLS = {"list_campaigns", "campaign_status", "get_scores", "get_disagreements", "analyze", "doctor"}
CONTROL_TOOLS = {"pause", "resume", "stop", "drain"}
START_TOOLS = {"init_campaign", "start_run", "import_judgments"}


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0


async def call(c, name, **args):
    r = await c.call_tool(name, args)
    text = r.content[0].text if r.content else ""
    return r.is_error, (r.structured_content if not r.is_error else text)


async def run_checks(root: Path):
    print("1. tool groups")
    async with Client(build_server(root)) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        ok(names == READ_TOOLS | CONTROL_TOOLS, f"default: read + control only ({len(names)} tools)")
    async with Client(build_server(root, allow_start=True)) as c:
        tools = (await c.list_tools()).tools
        names = {t.name for t in tools}
        ok(names == READ_TOOLS | CONTROL_TOOLS | START_TOOLS, "--allow-start adds init_campaign, start_run, import_judgments")
        ro = {t.name for t in tools if t.annotations and t.annotations.read_only_hint}
        ok(ro == READ_TOOLS, "exactly the read tools are annotated read-only")
        ok(all(t.description for t in tools), "every tool has a description")

        print("2. read tools")
        err, out = await call(c, "list_campaigns")
        an = [x for x in out["campaigns"] if x["campaign"] == "an"]
        ok(not err and an and an[0]["initialized"] and an[0]["photos"] == 126 and an[0]["state"] == "never run",
           f"list_campaigns: 'an', 126 photos, never run")
        err, out = await call(c, "campaign_status", campaign="an")
        ok(not err and out["spec"]["campaign_id"] == "an" and out["active_pid"] is None, "campaign_status")
        err, out = await call(c, "get_scores", campaign="an", limit=5)
        sc = [r["score"] for r in out["rows"]]
        ok(not err and len(sc) == 5 and sc == sorted(sc, reverse=True) and out["parcels_total"] == 126,
           "get_scores: 5 rows, best first, 126 total")
        err, out = await call(c, "get_scores", campaign="an", parcel_ids=["P0003", "P0010"])
        ok(not err and {r["parcel_id"] for r in out["rows"]} == {"P0003", "P0010"}, "get_scores by parcel id")
        err, out = await call(c, "analyze", campaign="an", tool="groups", by="neighborhood", groups_file="groups.csv")
        ok(not err and out["groups"] == 13 and out["rows_total"] == 13, "analyze groups via groups_file")
        err, out = await call(c, "analyze", campaign="an", tool="hierarchy", levels="region,neighborhood",
                              groups_file="groups.csv", max_rows=10)
        ok(not err and len(out["table"]) == 10 and out["rows_total"] == 126 and "neighborhood" in out["tables"],
           "analyze hierarchy, rows capped by max_rows")
        ok(not list((root / "an" / "outputs").glob("analysis_*")), "MCP analysis writes no files")

        print("3. scoping and errors")
        for bad in ("../an", "..", "an/../an", "C:\\\\Windows"):
            err, msg = await call(c, "campaign_status", campaign=bad)
            ok(err and "invalid campaign name" in msg or "no campaign" in msg, f"refused campaign name {bad!r}")
        (root / "outside.csv").write_text("parcel_id,x\nP0001,a\n")
        err, msg = await call(c, "analyze", campaign="an", tool="groups", by="x", groups_file="../outside.csv")
        ok(err and "inside the campaign folder" in msg, "groups_file outside the folder refused")
        err, msg = await call(c, "analyze", campaign="an", tool="groups", by="nope", groups_file="groups.csv")
        ok(err and "available" in msg, "unknown column: error lists the available ones")
        err, msg = await call(c, "get_disagreements", campaign="an")
        ok(err and "photos-only" in msg, "get_disagreements on a photos-only campaign explains why not")
        err, msg = await call(c, "analyze", campaign="an", tool="groups")
        ok(err and "needs by" in msg, "missing argument explained")

        print("4. control")
        err, out = await call(c, "pause", campaign="an", release_gpu=True)
        ok(not err and out["runner_pid"] is None and "no run is active" in out["note"], "pause with no run: logged, says so")

        print("5. start tools")
        b = root / "b"
        new_campaign(b)
        for p in (root / "an" / "photos").iterdir():
            shutil.copy(p, b / "photos" / p.name)
        (b / "campaign.toml").write_text((b / "campaign.toml").read_text().replace('screen  = "visible"', 'screen  = ""'))
        err, out = await call(c, "init_campaign", campaign="b")
        ok(not err and out["photos"] == 126 and "photos-only" in out["report"], "init_campaign")
        err, out = await call(c, "import_judgments", campaign="b", from_campaign="an", sources="all")
        from hotornot.campaign import store_for as _sf
        n_src = _sf(root / "an").conn.execute("SELECT count(*) FROM comparisons").fetchone()[0]
        ok(not err and out["imported"] == n_src, f"import_judgments: all {n_src} comparisons from 'an' "
           f"({out.get('imported') if not err else out})")
        # a CAMA-seeded campaign on the same photos: get_disagreements works there
        import pandas as pd
        cm = root / "cama"
        new_campaign(cm)
        for p in (root / "an" / "photos").iterdir():
            shutil.copy(p, cm / "photos" / p.name)
        ids = sorted(p.stem for p in (cm / "photos").iterdir())
        pd.DataFrame({"FolioID": ids, "Grade": [2 + k % 4 for k in range(len(ids))],
                      "YearBuilt": [1960 + k % 40 for k in range(len(ids))],
                      "EffYear": [1980 + (k * 7) % 40 for k in range(len(ids))]}).to_csv(cm / "seed.csv", index=False)
        t = (cm / "campaign.toml").read_text().replace('screen  = "visible"', 'screen  = ""')
        for a, b in (('seed     = ""', 'seed     = "seed.csv"'), ('grade          = ""', 'grade          = "Grade"'),
                     ('year_built     = ""', 'year_built     = "YearBuilt"'),
                     ('effective_year = ""', 'effective_year = "EffYear"')):
            t = t.replace(a, b)
        (cm / "campaign.toml").write_text(t)
        await call(c, "init_campaign", campaign="cama")
        await call(c, "import_judgments", campaign="cama", from_campaign="an", sources="all")
        err, out = await call(c, "get_disagreements", campaign="cama", n=5)
        ok(not err and len(out["rows"]) == 5 and out["label"] == "effective_age"
           and all(r["photo"] for r in out["rows"]), "get_disagreements on a CAMA campaign: rows with photo paths")

        # a live process holding the campaign: start_run must refuse (and not start a GPU run)
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            from hotornot.campaign import store_for
            hb = heartbeat_path(store_for(root / "an"), "an")
            hb.write_text(json.dumps({"state": "running", "pid": holder.pid}))
            err, msg = await call(c, "start_run", campaign="an", max_calls=1)
            ok(err and "already running" in msg, "start_run refuses while another process holds the campaign")
            err, out = await call(c, "list_campaigns")
            st = [x for x in out["campaigns"] if x["campaign"] == "an"][0]["state"]
            ok(st == "running", f"list_campaigns shows the live run ({st})")
        finally:
            holder.kill()
            holder.wait()
        err, out = await call(c, "list_campaigns")
        st = [x for x in out["campaigns"] if x["campaign"] == "an"][0]["state"]
        ok("interrupted" in st, f"dead holder reads as interrupted ({st})")
        hb.unlink()

    print("6. over stdio")
    params = StdioServerParameters(command=sys.executable, args=["-m", "hotornot.mcp_server", "--root", str(root)],
                                   cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)})
    async with Client(params) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        ok(names == READ_TOOLS | CONTROL_TOOLS, "stdio: handshake and tool list")
        err, out = await call(c, "get_scores", campaign="an", limit=3)
        ok(not err and len(out["rows"]) == 3, "stdio: get_scores returns structured rows")


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        d, store, *_ = build(tmp)            # campaign 'an' at tmp/s0/an, groups.csv inside it
        asyncio.run(run_checks(d.parent))
    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    return 1 if ok.failed else 0


if __name__ == "__main__":
    sys.exit(main())
