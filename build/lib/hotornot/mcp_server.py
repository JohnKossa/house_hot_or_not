"""MCP server: lets an office's in-house LLM read, steer and analyze campaigns.

Runs over stdio on the office's own machine; nothing listens on the network.

    python -m hotornot.mcp_server --root campaigns            # read + control tools
    python -m hotornot.mcp_server --root campaigns --allow-start

Scope: only campaign folders directly under --root, addressed by folder name.
Tools never take arbitrary paths (a groups file must sit inside the campaign).
The operations themselves live in hotornot.service (shared with the web app).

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
import sys
from pathlib import Path
from typing import Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import service as S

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


def _tool(fn):
    """Over stdio, stdout IS the protocol stream: any stray print from library code
    (e.g. a seed-loading warning) would corrupt it, so send it to stderr. Service
    errors become tool errors the assistant can relay."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with contextlib.redirect_stdout(sys.stderr):
            try:
                return fn(*a, **k)
            except S.ServiceError as e:
                raise ToolError(str(e)) from e
    return wrapper


def build_server(root: Path, allow_start: bool = False) -> MCPServer:
    root = Path(root).resolve()
    server = MCPServer("hotornot", instructions=INSTRUCTIONS, version="0.1.0")

    # -- read -------------------------------------------------------------------------

    @server.tool(annotations=READ)
    @_tool
    def list_campaigns() -> dict[str, Any]:
        """List campaign folders: name, whether initialized, photo count, run state and usage."""
        return S.list_campaigns(root)

    @server.tool(annotations=READ)
    @_tool
    def campaign_status(campaign: str) -> dict[str, Any]:
        """Spec, usage, live heartbeat (state, phase, calls/hour, mean SE, ETA) and recent events."""
        return S.campaign_status(root, campaign)

    @server.tool(annotations=READ)
    @_tool
    def get_scores(campaign: str, limit: int = 50, offset: int = 0,
                   order: Literal["best_first", "worst_first"] = "best_first",
                   parcel_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """Fitted score per parcel (higher = better on the scale) with SE, number of
        comparisons and connected component (0 = main; others aren't comparable to it).
        Paginate with limit/offset, or ask for specific parcel_ids."""
        return S.get_scores(root, campaign, limit, offset, order, parcel_ids)

    @server.tool(annotations=READ)
    @_tool
    def get_disagreements(campaign: str, n: int = 20, min_visible: float = 0.0) -> dict[str, Any]:
        """CAMA-seeded campaigns only: parcels where the photo score and the CAMA label
        (e.g. effective age) disagree most, within grade. min_visible drops photos whose
        stored 'house is visible' screen is below this probability (0 = keep all)."""
        return S.get_disagreements(root, campaign, n, min_visible)

    @server.tool(annotations=READ)
    @_tool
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
        return S.analyze(root, campaign, tool, by, levels, within, groups_file, min_n, p_min, max_rows)

    @server.tool(annotations=READ)
    @_tool
    def doctor() -> dict[str, Any]:
        """Check this machine (GPU, VRAM, 4-bit support, disk, cached model weights) and
        recommend a hardware profile. Offline; loads no model."""
        from .doctor import diagnose
        return S.clean(diagnose())

    # -- control ---------------------------------------------------------------------------

    @server.tool(annotations=CONTROL)
    @_tool
    def pause(campaign: str, release_gpu: bool = False) -> dict[str, Any]:
        """Pause a running campaign after the comparison in flight. release_gpu unloads the
        model so the GPU is free for other work (it reloads on resume)."""
        return S.control(root, campaign, "pause", "mcp", release_gpu)

    @server.tool(annotations=CONTROL)
    @_tool
    def resume(campaign: str) -> dict[str, Any]:
        """Resume a paused campaign."""
        return S.control(root, campaign, "resume", "mcp")

    @server.tool(annotations=CONTROL)
    @_tool
    def stop(campaign: str) -> dict[str, Any]:
        """Stop a running campaign after the comparison in flight; it saves a final fit.
        Nothing is lost: a later start_run continues from the stored comparisons."""
        return S.control(root, campaign, "stop", "mcp")

    @server.tool(annotations=CONTROL)
    @_tool
    def drain(campaign: str) -> dict[str, Any]:
        """Finish the current batch of comparisons, save a final fit, then stop."""
        return S.control(root, campaign, "drain", "mcp")

    if not allow_start:
        return server

    # -- start (opt-in) ---------------------------------------------------------------------

    @server.tool(annotations=START)
    @_tool
    def init_campaign(campaign: str) -> dict[str, Any]:
        """Validate the campaign folder's photos (and CAMA extract, if configured), draw the
        sample and register the campaign. Safe to repeat: adds only new photos. Refuses a
        changed model/prompt (a different judge needs a new campaign)."""
        return S.init(root, campaign)

    @server.tool(annotations=START)
    @_tool
    def start_run(campaign: str, max_calls: Optional[int] = None,
                  max_gpu_hours: Optional[float] = None) -> dict[str, Any]:
        """Start the campaign's run loop in the background on this machine's GPU. Uses GPU
        time until a budget, a stopping rule, or stop/pause. Refuses if a run is already
        active. max_calls / max_gpu_hours override the campaign's budget."""
        return S.start_run(root, campaign, max_calls, max_gpu_hours)

    @server.tool(annotations=START)
    @_tool
    def import_judgments(campaign: str, from_campaign: str,
                         sources: str = "bootstrap,random,swap", include_screens: bool = True) -> dict[str, Any]:
        """Copy judgments from another campaign under the same root into this one, where the
        model, prompt text, layout and resolution all match (photos matched by content).
        Imported rows inform the fit but don't count against the budget. sources: comma
        list, or 'all'."""
        return S.import_from(root, campaign, from_campaign, sources, include_screens)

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
