"""Campaign operations shared by every front end (MCP server, web app).

All functions are scoped to a ROOT folder that holds campaign folders, and take
a campaign by folder name (never an arbitrary path). They return JSON-safe
dicts and raise ServiceError with a message meant for the person or assistant
using the front end.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import analysis as A
from .campaign import CampaignError, read_config, store_for
from .runtime import PinMismatch, active_runner, load_spec, send_control, status

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
REPO = Path(__file__).resolve().parents[1]
TOOLS = ("groups", "hierarchy", "head-to-head", "compare-groupings", "merge-candidates")


class ServiceError(ValueError):
    pass


def clean(obj):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    return json.loads(json.dumps(obj, default=A._clean), parse_constant=lambda _: None)


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ServiceError:
        raise
    except (CampaignError, A.AnalysisError, PinMismatch, LookupError, ValueError, KeyError, FileNotFoundError) as e:
        raise ServiceError(str(e)) from e


def campaign_dir(root: Path, name: str, must_exist: bool = True) -> Path:
    root = Path(root).resolve()
    if not NAME_RE.match(name or ""):
        raise ServiceError(f"invalid campaign name {name!r} (letters, digits, . _ - only)")
    d = (root / name).resolve()
    if d.parent != root:
        raise ServiceError(f"invalid campaign name {name!r}")
    if must_exist and not (d / "campaign.toml").exists():
        raise ServiceError(f"no campaign {name!r} under {root}")
    return d


def open_campaign(root: Path, name: str):
    d = campaign_dir(root, name)
    cfg = _guard(read_config, d)
    store = store_for(d)
    if load_spec(store, cfg["name"]) is None:
        raise ServiceError(f"campaign {name!r} isn't initialized yet")
    return d, cfg, store


# -- read -------------------------------------------------------------------------------

def list_campaigns(root: Path) -> dict:
    root = Path(root).resolve()
    out = []
    for d in sorted(p for p in root.iterdir() if (p / "campaign.toml").exists()) if root.is_dir() else []:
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
                    state = hb.get("state")
                elif not hb:
                    state = "never run"
                elif hb.get("state") == "stopped":
                    state = f"stopped ({hb.get('phase')})"
                else:
                    state = "not running (last run was interrupted)"
                row.update(initialized=True, photos=st["photos"], scale=st["spec"]["prompt_id"],
                           profile=cfg["profile"], state=state, running=bool(st["active_pid"]),
                           usage=st["usage"], max_calls=st["spec"]["max_calls"],
                           max_gpu_hours=st["spec"]["max_gpu_hours"])
        except Exception as e:      # one broken folder shouldn't hide the others
            row["error"] = str(e)
        out.append(row)
    return clean({"root": str(root), "campaigns": out})


def campaign_status(root: Path, name: str) -> dict:
    d, cfg, store = open_campaign(root, name)
    st = _guard(status, store, cfg["name"])
    rep = d / "outputs" / "init_report.txt"
    st["init_report"] = rep.read_text(encoding="utf-8") if rep.exists() else None
    st["outputs_dir"] = str(d / "outputs")
    st["profile"] = cfg["profile"]
    from .runtime import pinned_comparisons
    c = pinned_comparisons(store, load_spec(store, cfg["name"]))
    total = int((c.source != "photo_dup").sum()) if len(c) else 0
    st["comparisons_total"] = total
    st["comparisons_imported"] = max(total - int(st["usage"]["pair_calls"]), 0)
    return clean(st)


def get_scores(root: Path, name: str, limit: int = 50, offset: int = 0, order: str = "best_first",
               parcel_ids: Optional[list] = None) -> dict:
    _, cfg, store = open_campaign(root, name)
    cd = _guard(A.CampaignData, store, cfg["name"])
    f = cd.res.folio_scores()
    f = f.sort_values("score", ascending=(order == "worst_first")).reset_index(drop=True)
    f["rank_best_first"] = f.score.rank(ascending=False, method="min").astype(int)
    total = len(f)
    if parcel_ids:
        f = f[f.folio_id.isin([str(x) for x in parcel_ids])]
    else:
        f = f.iloc[max(offset, 0): max(offset, 0) + max(min(int(limit), 1000), 1)]
    cols = ["folio_id", "score", "se", "n_comparisons", "component", "rank_best_first"]
    rows = A.records(f[cols].rename(columns={"folio_id": "parcel_id"}))
    return clean({"campaign": name, "scale": cd.spec.prompt_id, "parcels_total": total,
                  "components": cd.res.components[:10], "rows": rows})


def get_disagreements(root: Path, name: str, n: int = 20, min_visible: float = 0.0) -> dict:
    from .config import load_scales
    from .fit import disagreements
    _, cfg, store = open_campaign(root, name)
    cd = _guard(A.CampaignData, store, cfg["name"])
    try:
        seed = store.seed()
    except LookupError:
        raise ServiceError("photos-only campaign: there is no CAMA label to disagree with")
    sc = load_scales(cfg["scales_file"]).get(cd.spec.scale)
    if sc is None or not sc.label or sc.label not in seed.columns or seed[sc.label].isna().all():
        raise ServiceError(f"scale {cd.spec.scale} has no CAMA label column in this campaign's extract")
    ranked = _guard(disagreements, cd.res, seed, sc.label, 1 if sc.higher_is_better else -1, None)
    vis = {}
    if cd.spec.screen_prompt_id:
        s = store.screens(prompt_id=cd.spec.screen_prompt_id)
        if not s.empty:
            vis = s.groupby("folio_id").p_yes.max().to_dict()
    ranked["visible_p"] = ranked.folio_id.map(vis)
    if min_visible > 0:
        ranked = ranked[ranked.visible_p.fillna(1.0) >= min_visible]
    ranked = ranked.head(max(min(int(n), 500), 1))
    photo = dict(zip(cd.photos.folio_id, cd.photos.path))
    ranked["photo"] = ranked.folio_id.map(photo)
    keep = [c for c in ["folio_id", "grade", "year_built", "effective_year", sc.label, "score", "se",
                        "score_pct", "label_pct", "direction", "visible_p", "photo"] if c in ranked.columns]
    return clean({"campaign": name, "label": sc.label,
                  "rows": A.records(ranked[keep].rename(columns={"folio_id": "parcel_id"}))})


EXPORT_NOTE = (
    "score: position on the campaign's question, higher = better (direction already applied). "
    "se: uncertainty of the score. rank / percentile: among comparable parcels only (status 'ranked'). "
    "Scores are relative to this campaign: not dollar values, grades or ages.")


def export_scores(root: Path, name: str):
    """Every parcel in the campaign, one row each, as a DataFrame plus a summary.

    status: 'ranked' (in the main linked group: comparable, has a rank),
    'not comparable yet' (only linked to a separate group of photos),
    'not compared yet' (no comparisons). Parcels that share one photo share its score.
    CAMA columns (grade, years, neighborhood, extras) are added when the campaign has an extract;
    visible_p when the visibility check ran."""
    import pandas as pd
    _, cfg, store = open_campaign(root, name)
    cd = _guard(A.CampaignData, store, cfg["name"])
    f = cd.res.folio_scores()[["folio_id", "score", "se", "n_comparisons", "component"]]
    df = cd.photos[["folio_id", "photo_sha256", "path"]].merge(f, on="folio_id", how="left")
    main = df.component == 0
    df["status"] = "not compared yet"
    df.loc[df.score.notna() & ~main, "status"] = "not comparable yet"
    df.loc[main, "status"] = "ranked"
    df["rank"] = df.score.where(main).rank(ascending=False, method="min")
    n_main = int(main.sum())
    df["percentile"] = (df.score.where(main).rank(pct=True) * 100).round(1) if n_main else None
    df["n_comparisons"] = df.n_comparisons.fillna(0).astype(int)

    if cd.spec.screen_prompt_id:                     # visibility check, by photo
        s = store.screens(prompt_id=cd.spec.screen_prompt_id)
        if not s.empty:
            s = s[s.judge_id == cd.spec.judge_id]
            df["visible_p"] = df.photo_sha256.map(s.groupby("photo_sha256").p_yes.max()).round(3)

    cama_cols = []
    try:
        seed = store.seed()
        extra = pd.json_normalize(seed.extra_json.map(lambda x: json.loads(x) if x else {}))
        seed = pd.concat([seed.drop(columns=["extra_json"]).reset_index(drop=True), extra], axis=1)
        keep = [c for c in ("grade", "year_built", "effective_year", "effective_age", "neighborhood")
                if c in seed.columns and seed[c].notna().any()]
        keep += [c for c in extra.columns if c not in keep]
        df = df.merge(seed[["folio_id", *keep]], on="folio_id", how="left")
        cama_cols = keep
    except LookupError:
        pass                                          # photos-only campaign

    df = df.rename(columns={"folio_id": "parcel_id", "path": "photo_file"})
    df["score"] = df.score.round(4)
    df["se"] = df.se.round(4)
    cols = (["parcel_id", "rank", "percentile", "score", "se", "n_comparisons", "status"]
            + (["visible_p"] if "visible_p" in df.columns else []) + cama_cols + ["photo_file"])
    df = df.sort_values(["rank", "parcel_id"], na_position="last")[cols].reset_index(drop=True)
    df["rank"] = df["rank"].astype("Int64")
    summary = {"campaign": name, "scale": cd.spec.prompt_id, "judge": cd.spec.judge_id,
               "parcels": int(len(df)), "ranked": n_main,
               "not_comparable_yet": int((df.status == "not comparable yet").sum()),
               "not_compared_yet": int((df.status == "not compared yet").sum()),
               "comparisons": int((cd.c.source != "photo_dup").sum()), "cama_columns": cama_cols,
               "note": EXPORT_NOTE}
    return df, summary


def export_scores_csv(root: Path, name: str, out: Optional[Path] = None) -> dict:
    """Write the export as CSV (UTF-8 with BOM, so Excel opens it cleanly).
    Default location: the campaign's outputs folder, timestamped."""
    d = campaign_dir(root, name)
    df, summary = export_scores(root, name)
    out = Path(out) if out else d / "outputs" / f"scores_{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return {**summary, "file": str(out)}


def group_columns(root: Path, name: str) -> dict:
    """Columns available for grouping from the campaign's CAMA snapshot (none in photos-only)."""
    _, cfg, store = open_campaign(root, name)
    try:
        g = A.load_groups(store, [])
    except A.AnalysisError:
        return {"campaign": name, "columns": [], "source": None}
    seed = store.seed()
    extra = sorted({k for s in seed.extra_json.dropna() for k in json.loads(s)})
    base = [c for c in ("neighborhood", "grade", "year_built") if c in seed.columns and seed[c].notna().any()]
    return {"campaign": name, "columns": base + [c for c in extra if c not in base], "source": "CAMA extract",
            "parcels": int(len(g))}


def analyze(root: Path, name: str, tool: str, by: Optional[str] = None, levels: Optional[str] = None,
            within: Optional[str] = None, groups_file: Optional[str] = None, min_n: int = 1,
            p_min: float = 0.2, max_rows: int = 100) -> dict:
    if tool not in TOOLS:
        raise ServiceError(f"unknown analysis {tool!r}; one of {', '.join(TOOLS)}")
    d, cfg, store = open_campaign(root, name)
    gf = None
    if groups_file:
        gf = (d / groups_file).resolve()
        if d not in gf.parents or not gf.exists():
            raise ServiceError("groups_file must be an existing file inside the campaign folder")
    split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]
    cols = split(levels if tool == "hierarchy" else by)
    if not cols:
        raise ServiceError(f"{tool} needs {'levels' if tool == 'hierarchy' else 'by'}")
    load = list(dict.fromkeys(cols + ([within] if within else [])))
    cd = _guard(A.CampaignData, store, cfg["name"])
    groups = _guard(A.load_groups, store, load, gf)
    gs = groups.set_index("folio_id")
    if tool == "groups":
        res = _guard(A.group_summary, cd, gs[cols[0]], cols[0])
    elif tool == "head-to-head":
        res = _guard(A.head_to_head, cd, gs[cols[0]], cols[0], min_n)
    elif tool == "compare-groupings":
        res = _guard(A.compare_groupings, cd, groups, cols)
    elif tool == "merge-candidates":
        res = _guard(A.merge_candidates, cd, groups, cols[0], within, p_min)
    else:
        res = _guard(A.hierarchy, cd, groups, cols)
    cap = max(min(int(max_rows), 2000), 1)
    res = dict(res)
    res["rows_total"] = len(res["table"])
    res["table"] = res["table"][:cap]
    if "tables" in res:
        res["tables"] = {k: v[:cap] for k, v in res["tables"].items()}
    return clean(res)


# -- control and start --------------------------------------------------------------------

def control(root: Path, name: str, command: str, origin: str, release_gpu: bool = False) -> dict:
    _, cfg, store = open_campaign(root, name)
    pid = active_runner(store, cfg["name"])
    extra = {"release_gpu": True} if release_gpu and command == "pause" else {}
    cid = _guard(send_control, store, cfg["name"], command, origin=origin, **extra)
    return {"campaign": name, "command": command, "control_id": cid, "runner_pid": pid, **extra,
            "note": ("applied after the comparison in flight" if pid else
                     "no run is active; the command is logged but a new run starts fresh")}


def start_run(root: Path, name: str, max_calls: Optional[int] = None,
              max_gpu_hours: Optional[float] = None) -> dict:
    """Start the run loop as a detached background process (survives the front end closing)."""
    d, cfg, store = open_campaign(root, name)
    pid = active_runner(store, cfg["name"])
    if pid:
        raise ServiceError(f"campaign {name!r} is already running (process {pid})")
    args = [sys.executable, "-m", "hotornot.probe_cli", "campaign-run", str(d)]
    if max_calls is not None:
        args += ["--max-calls", str(int(max_calls))]
    if max_gpu_hours is not None:
        args += ["--hours", str(float(max_gpu_hours))]
    log = d / "outputs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log.parent.mkdir(exist_ok=True)
    flags = 0
    if os.name == "nt":      # survive the front end closing, no console window
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    with open(log, "ab") as fh:
        proc = subprocess.Popen(args, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags,
                                start_new_session=(os.name != "nt"))
    return {"campaign": name, "pid": proc.pid, "log": str(log),
            "note": "running in the background; watch its status, steer with pause/stop"}


def init(root: Path, name: str, log=None) -> dict:
    from .campaign import init_campaign
    d = campaign_dir(root, name)
    lines = []

    def tee(*parts):                       # keep the report AND stream it to the caller's log
        msg = " ".join(str(p) for p in parts)
        lines.append(msg)
        if log:
            log(msg)

    out = _guard(init_campaign, d, log=tee)
    return clean({**out, "report": "\n".join(lines)})


def import_from(root: Path, name: str, from_name: str, sources: str = "bootstrap,random,swap",
                include_screens: bool = True) -> dict:
    from .campaign import import_judgments
    d, _, _ = open_campaign(root, name)
    src = campaign_dir(root, from_name) / "store.sqlite"
    srcs = None if sources == "all" else [s.strip() for s in sources.split(",") if s.strip()]
    return clean(_guard(import_judgments, d, src, srcs, include_screens, log=lambda *a, **k: None))
