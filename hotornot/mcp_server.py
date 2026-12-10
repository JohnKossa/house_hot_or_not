"""MCP server: lets an office's in-house LLM read, steer and analyze campaigns.

Runs over stdio on the office's own machine; nothing listens on the network.

    python -m hotornot.mcp_server --root campaigns            # read + control tools
    python -m hotornot.mcp_server --root campaigns --allow-start

Scope: only campaign folders directly under --root, addressed by folder name.
Tools never take arbitrary paths (a groups file must sit inside the campaign).

Tool groups
  read     list_campaigns, campaign_status, get_scores, get_disagreements,
           analyze, doctor -- no GPU, no writes
  control  pause, resume, stop, drain -- steer a running campaign
  start    init_campaign, start_run, import_judgments -- only with
           --allow-start: they spend GPU hours or change a campaign's data
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import analysis as A
from .campaign import CampaignError, read_config, store_for
from .runtime import (COMMANDS, active_runner, load_spec, send_control, status)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
REPO = Path(__file__).resolve().parents[1]

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
CONTROL = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
START = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)

INSTRUCTIONS = """\
House photo ranking campaigns (pairwise comparisons judged by a local vision model).
Each campaign is a folder of photos named by parcel id; scores are fitted from the
comparisons, higher = better on the campaign's scale (e.g. condition). Scores in
different disconnected parts of the comparison graph are not comparable; analysis
results flag this. Use campaign_status before steering a run. pause/stop take effect
after the comparison in flight. Analysis tools read existing comparisons only.
"""


def _stdout_to_stderr(fn):
    """Over stdio, stdout IS the protocol stream: any stray print from library code
    (e.g. a seed-loading warning) would corrupt it. Send it to stderr instead."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*a, **k)
    return wrapper


def _clean(obj):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    return json.loads(json.dumps(obj, default=A._clean), parse_constant=lambda _: None)


def build_server(root: Path, allow_start: bool = False) -> MCPServer:
    root = Path(root).resolve()
    server = MCPServer("hotornot", instructions=INSTRUCTIONS,
                       version="0.1.0")

    def cdir(campaign: str) -> Path:
        if not NAME_RE.match(campaign or ""):
            raise ToolError(f"invalid campaign name {campaign!r}")
        d = (root / campaign).resolve()
        if d.parent != root or not (d / "campaign.toml").exists():
            raise ToolError(f"no campaign {campaign!r} under {root}; see list_campaigns")
        return d

    def opened(campaign: str):
        d = cdir(campaign)
        cfg = read_config(d)
        store = store_for(d)
        if load_spec(store, cfg["name"]) is None:
            raise ToolError(f"campaign {campaign!r} isn't initialized yet")
        return d, cfg, store

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except ToolError:
            raise
        except (CampaignError, A.AnalysisError, LookupError, ValueError, KeyError) as e:
            raise ToolError(str(e)) from e

    # -- read -------------------------------------------------------------------------

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def list_campaigns() -> dict[str, Any]:
        """List campaign folders: name, whether initialized, photo count, run state and usage."""
        out = []
        for d in sorted(p for p in root.iterdir() if (p / "campaign.toml").exists()):
            row = {"campaign": d.name}
            try:
                cfg = read_config(d)
                store = store_for(d)
                if load_spec(store, cfg["name"]) is None:
                    row["initialized"] = False
                else:
                    st = status(store, cfg["name"])
                    hb = st["heartbeat"] or {}
                    if st["active_pid"]:
                        state = hb.get("state")            # running / paused / draining
                    elif not hb:
                        state = "never run"
                    elif hb.get("state") == "stopped":
                        state = f"stopped ({hb.get('phase')})"
                    else:
                        state = "not running (last run was interrupted)"
                    row.update(initialized=True, photos=st["photos"], scale=st["spec"]["prompt_id"],
                               state=state, usage=st["usage"])
            except Exception as e:      # one broken folder shouldn't hide the others
                row["error"] = str(e)
            out.append(row)
        return _clean({"root": str(root), "campaigns": out})

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def campaign_status(campaign: str) -> dict[str, Any]:
        """Spec, usage, live heartbeat (state, phase, calls/hour, mean SE, ETA) and recent events."""
        _, cfg, store = opened(campaign)
        return _clean(guard(status, store, cfg["name"]))

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def get_scores(campaign: str, limit: int = 50, offset: int = 0,
                   order: Literal["best_first", "worst_first"] = "best_first",
                   parcel_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """Fitted score per parcel (higher = better on the scale) with SE, number of
        comparisons and connected component (0 = main; others aren't comparable to it).
        Paginate with limit/offset, or ask for specific parcel_ids."""
        _, cfg, store = opened(campaign)
        cd = guard(A.CampaignData, store, cfg["name"])
        f = cd.res.folio_scores()
        f = f.sort_values("score", ascending=(order == "worst_first")).reset_index(drop=True)
        f["rank_best_first"] = f.score.rank(ascending=False, method="min").astype(int)
        total = len(f)
        if parcel_ids:
            f = f[f.folio_id.isin([str(x) for x in parcel_ids])]
        else:
            f = f.iloc[max(offset, 0): max(offset, 0) + max(min(limit, 1000), 1)]
        cols = ["folio_id", "score", "se", "n_comparisons", "component", "rank_best_first"]
        rows = A.records(f[cols].rename(columns={"folio_id": "parcel_id"}))
        return _clean({"campaign": campaign, "scale": cd.spec.prompt_id, "parcels_total": total,
                       "components": cd.res.components[:10], "rows": rows})

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def get_disagreements(campaign: str, n: int = 20, min_visible: float = 0.0) -> dict[str, Any]:
        """CAMA-seeded campaigns only: parcels where the photo score and the CAMA label
        (e.g. effective age) disagree most, within grade. min_visible drops photos whose
        stored 'house is visible' screen is below this probability (0 = keep all)."""
        from .config import load_scales
        from .fit import disagreements
        _, cfg, store = opened(campaign)
        cd = guard(A.CampaignData, store, cfg["name"])
        try:
            seed = store.seed()
        except LookupError:
            raise ToolError("photos-only campaign: there is no CAMA label to disagree with")
        sc = load_scales(cfg["scales_file"]).get(cd.spec.scale)
        if sc is None or not sc.label or sc.label not in seed.columns or seed[sc.label].isna().all():
            raise ToolError(f"scale {cd.spec.scale} has no CAMA label column in this campaign's extract")
        ranked = guard(disagreements, cd.res, seed, sc.label, 1 if sc.higher_is_better else -1, None)
        vis = {}
        if cd.spec.screen_prompt_id:
            s = store.screens(prompt_id=cd.spec.screen_prompt_id)
            if not s.empty:
                vis = s.groupby("folio_id").p_yes.max().to_dict()
        ranked["visible_p"] = ranked.folio_id.map(vis)
        if min_visible > 0:
            ranked = ranked[ranked.visible_p.fillna(1.0) >= min_visible]
        ranked = ranked.head(max(min(n, 500), 1))
        photo = dict(zip(cd.photos.folio_id, cd.photos.path))
        ranked["photo"] = ranked.folio_id.map(photo)
        keep = [c for c in ["folio_id", "grade", "year_built", "effective_year", sc.label, "score", "se",
                            "score_pct", "label_pct", "direction", "visible_p", "photo"] if c in ranked.columns]
        return _clean({"campaign": campaign, "label": sc.label,
                       "rows": A.records(ranked[keep].rename(columns={"folio_id": "parcel_id"}))})

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def analyze(campaign: str,
                tool: Literal["groups", "hierarchy", "head-to-head", "compare-groupings", "merge-candidates"],
                by: Optional[str] = None, levels: Optional[str] = None, within: Optional[str] = None,
                groups_file: Optional[str] = None, min_n: int = 1, p_min: float = 0.2,
                max_rows: int = 100) -> dict[str, Any]:
        """Re-aggregate the campaign's comparisons by a grouping column (no GPU).
        by: column name (compare-groupings: comma list). levels: hierarchy levels, top
        first, e.g. "region,neighborhood". within: parent column for merge-candidates.
        groups_file: CSV inside the campaign folder with parcel_id + columns; default is
        the campaign's CAMA extract. Scores read higher = better."""
        d, cfg, store = opened(campaign)
        gf = None
        if groups_file:
            gf = (d / groups_file).resolve()
            if d not in gf.parents or not gf.exists():
                raise ToolError("groups_file must be an existing file inside the campaign folder")
        split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]
        cols = split(levels if tool == "hierarchy" else by)
        if not cols:
            raise ToolError(f"{tool} needs {'levels' if tool == 'hierarchy' else 'by'}")
        load = list(dict.fromkeys(cols + ([within] if within else [])))
        cd = guard(A.CampaignData, store, cfg["name"])
        groups = guard(A.load_groups, store, load, gf)
        gs = groups.set_index("folio_id")
        if tool == "groups":
            res = guard(A.group_summary, cd, gs[cols[0]], cols[0])
        elif tool == "head-to-head":
            res = guard(A.head_to_head, cd, gs[cols[0]], cols[0], min_n)
        elif tool == "compare-groupings":
            res = guard(A.compare_groupings, cd, groups, cols)
        elif tool == "merge-candidates":
            res = guard(A.merge_candidates, cd, groups, cols[0], within, p_min)
        else:
            res = guard(A.hierarchy, cd, groups, cols)
        cap = max(min(max_rows, 2000), 1)
        res = dict(res)
        res["rows_total"] = len(res["table"])
        res["table"] = res["table"][:cap]
        if "tables" in res:
            res["tables"] = {k: v[:cap] for k, v in res["tables"].items()}
        return _clean(res)

    @server.tool(annotations=READ)
    @_stdout_to_stderr
    def doctor() -> dict[str, Any]:
        """Check this machine (GPU, VRAM, 4-bit support, disk, cached model weights) and
        recommend a hardware profile. Offline; loads no model."""
        from .doctor import diagnose
        return _clean(diagnose())

    # -- control ---------------------------------------------------------------------------

    def _control(campaign: str, command: str, **extra) -> dict[str, Any]:
        _, cfg, store = opened(campaign)
        pid = active_runner(store, cfg["name"])
        cid = send_control(store, cfg["name"], command, origin="mcp", **extra)
        return {"campaign": campaign, "command": command, "control_id": cid, "runner_pid": pid,
                "note": ("applied after the comparison in flight" if pid else
                         "no run is active; the command is logged but a new run starts fresh")}

    @server.tool(annotations=CONTROL)
    @_stdout_to_stderr
    def pause(campaign: str, release_gpu: bool = False) -> dict[str, Any]:
        """Pause a running campaign after the comparison in flight. release_gpu unloads the
        model so the GPU is free for other work (it reloads on resume)."""
        return _control(campaign, "pause", **({"release_gpu": True} if release_gpu else {}))

    @server.tool(annotations=CONTROL)
    @_stdout_to_stderr
    def resume(campaign: str) -> dict[str, Any]:
        """Resume a paused campaign."""
        return _control(campaign, "resume")

    @server.tool(annotations=CONTROL)
    @_stdout_to_stderr
    def stop(campaign: str) -> dict[str, Any]:
        """Stop a running campaign after the comparison in flight; it saves a final fit.
        Nothing is lost: a later start_run continues from the stored comparisons."""
        return _control(campaign, "stop")

    @server.tool(annotations=CONTROL)
    @_stdout_to_stderr
    def drain(campaign: str) -> dict[str, Any]:
        """Finish the current batch of comparisons, save a final fit, then stop."""
        return _control(campaign, "drain")

    assert set(COMMANDS) == {"pause", "resume", "stop", "drain"}

    if not allow_start:
        return server

    # -- start (opt-in) ---------------------------------------------------------------------

    @server.tool(annotations=START)
    @_stdout_to_stderr
    def init_campaign(campaign: str) -> dict[str, Any]:
        """Validate the campaign folder's photos (and CAMA extract, if configured), draw the
        sample and register the campaign. Safe to repeat: adds only new photos. Refuses a
        changed model/prompt (a different judge needs a new campaign)."""
        from .campaign import init_campaign as _init
        d = cdir(campaign)
        lines = []
        out = guard(_init, d, log=lines.append)
        return _clean({**out, "report": "\n".join(lines)})

    @server.tool(annotations=START)
    @_stdout_to_stderr
    def start_run(campaign: str, max_calls: Optional[int] = None, max_gpu_hours: Optional[float] = None) -> dict[str, Any]:
        """Start the campaign's run loop in the background on this machine's GPU. Uses GPU
        time until a budget, a stopping rule, or stop/pause. Refuses if a run is already
        active. max_calls / max_gpu_hours override the campaign's budget."""
        d, cfg, store = opened(campaign)
        pid = active_runner(store, cfg["name"])
        if pid:
            raise ToolError(f"campaign {campaign!r} is already running (process {pid})")
        args = [sys.executable, "-m", "hotornot.probe_cli", "campaign-run", str(d)]
        if max_calls is not None:
            args += ["--max-calls", str(int(max_calls))]
        if max_gpu_hours is not None:
            args += ["--hours", str(float(max_gpu_hours))]
        log = d / "outputs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log.parent.mkdir(exist_ok=True)
        flags = 0
        if os.name == "nt":      # survive the MCP host closing, no console window
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
        with open(log, "ab") as fh:
            proc = subprocess.Popen(args, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=flags,
                                    start_new_session=(os.name != "nt"))
        return {"campaign": campaign, "pid": proc.pid, "log": str(log),
                "note": "running in the background; poll campaign_status, steer with pause/stop"}

    @server.tool(annotations=START)
    @_stdout_to_stderr
    def import_judgments(campaign: str, from_campaign: str,
                         sources: str = "bootstrap,random,swap", include_screens: bool = True) -> dict[str, Any]:
        """Copy judgments from another campaign under the same root into this one, where the
        model, prompt text, layout and resolution all match (photos matched by content).
        Imported rows inform the fit but don't count against the budget. sources: comma
        list, or 'all'."""
        from .campaign import import_judgments as _imp
        d, _, _ = opened(campaign)
        src = cdir(from_campaign) / "store.sqlite"
        srcs = None if sources == "all" else [s.strip() for s in sources.split(",") if s.strip()]
        return _clean(guard(_imp, d, src, srcs, include_screens, log=lambda *a, **k: None))

    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=REPO / "campaigns", help="folder holding campaign folders")
    ap.add_argument("--allow-start", action="store_true",
                    help="also expose init_campaign / start_run / import_judgments (spend GPU time)")
    args = ap.parse_args(argv)
    if not args.root.is_dir():
        raise SystemExit(f"{args.root} is not a folder")
    build_server(args.root, args.allow_start).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
