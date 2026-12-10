"""Campaign directories: `campaign init` and `campaign run`.

A campaign is one folder; everything the runtime writes stays inside it:

    <dir>/
      campaign.toml          what to run (see TEMPLATE below)
      photos/                <parcel id>.jpg|jpeg|png  (or a manifest CSV)
      seed.csv               optional CAMA extract keyed by parcel id
      store.sqlite           append-only; the only state
      <name>.heartbeat.json  written by the run loop
      outputs/               init report, photo issues, fits

Two modes, chosen by whether a seed file is given:
  CAMA-seeded  matchmaking cells (grade x build decade) and a grade warm start
               (matchmaking only; never part of the fit); stratified sample
  no-CAMA      photos only; uniform sample; the planner works without cells
Comparisons are the same in both, so CAMA can be attached later.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

from .config import DEFAULT_COLUMNS, REPO, load_scales, load_screens
from .runtime import CampaignSpec, PinMismatch, Runner, create_campaign, load_spec, save_spec
from .store import Store, _now, sha256_file

PHOTO_EXT = {".jpg", ".jpeg", ".png"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Model configurations sized to GPU memory. Only `standard` is validated
# (all SPEC findings so far); the others must pass the probe before release.
PROFILES = {
    "small":         {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "load_in_4bit": True,  "max_pixels": 1003520,
                      "vram_gb": 8,  "status": "untested"},
    "standard":      {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "load_in_4bit": True,  "max_pixels": 1003520,
                      "vram_gb": 12, "status": "validated"},
    "standard-fast": {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "load_in_4bit": True,  "max_pixels": 501760,
                      "vram_gb": 12, "status": "untested"},
    "large":         {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "load_in_4bit": False, "max_pixels": 1003520,
                      "vram_gb": 24, "status": "untested"},
    "xl":            {"model": "Qwen/Qwen2.5-VL-32B-Instruct", "load_in_4bit": True, "max_pixels": 1003520,
                      "vram_gb": 24, "status": "untested"},
}

TEMPLATE = """\
# Campaign config. Paths are relative to this file.

[campaign]
name     = "{name}"
photos   = "photos"        # folder of <parcel id>.jpg|jpeg|png
manifest = ""              # or a CSV with columns parcel_id, path (overrides `photos`)
seed     = ""              # optional CAMA extract (CSV); empty = photos-only mode
sample   = 0               # 0 = every photo; otherwise draw this many
rng_seed = 0

[judge]
profile = "standard"       # small | standard | standard-fast | large | xl
scale   = "condition"      # a scale from scales.toml
screen  = "visible"        # a screen from scales.toml; "" to skip
layout  = "question-first"

[budget]
max_calls      = 0         # pair calls; 0 = no limit
max_gpu_hours  = 0         # 0 = no limit
min_gain       = 0.001     # stop when the best available comparison is worth less
target_mean_se = 0         # stop when mean score SE reaches this; 0 = off

[scheduler]                # optional overrides of schedule.SchedulerConfig
batch_size = 200

# Only with a seed file: column names in YOUR extract.
[columns]
id             = "FolioID"
neighborhood   = ""
grade          = ""
grade_order    = []        # e.g. ["E","D","C","B","A"] if grade is a code
year_built     = ""
effective_year = ""
effective_age  = ""
"""


class CampaignError(ValueError):
    pass


# -- config --------------------------------------------------------------------------

def read_config(cdir: Path) -> dict:
    cdir = Path(cdir)
    path = cdir / "campaign.toml"
    if not path.exists():
        raise CampaignError(f"{path} not found (create one with `campaign-new {cdir}`)")
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    c = raw.get("campaign", {})
    judge = raw.get("judge", {})
    budget = raw.get("budget", {})
    prof = judge.get("profile", "standard")
    if prof not in PROFILES:
        raise CampaignError(f"unknown profile {prof!r}; one of {', '.join(PROFILES)}")
    rel = lambda v: (cdir / v).resolve() if v else None
    return {
        "dir": cdir.resolve(),
        "name": c.get("name") or cdir.name,
        "photos": rel(c.get("photos", "photos")),
        "manifest": rel(c.get("manifest", "")),
        "seed": rel(c.get("seed", "")),
        "sample": int(c.get("sample", 0) or 0),
        "rng_seed": int(c.get("rng_seed", 0) or 0),
        "profile": prof, "judge": {**PROFILES[prof], **{k: v for k, v in judge.items()
                                                          if k in ("model", "load_in_4bit", "max_pixels")}},
        "scale": judge.get("scale", "condition"),
        "screen": judge.get("screen", "visible") or None,
        "layout": judge.get("layout", "question-first"),
        "scales_file": rel(judge.get("scales_file", "")) or REPO / "scales.toml",
        "budget": {"max_calls": int(budget.get("max_calls", 0) or 0) or None,
                   "max_gpu_hours": float(budget.get("max_gpu_hours", 0) or 0) or None,
                   "min_gain": float(budget.get("min_gain", 1e-3)),
                   "target_mean_se": float(budget.get("target_mean_se", 0) or 0) or None},
        "scheduler": dict(raw.get("scheduler", {})),
        "columns": {**DEFAULT_COLUMNS, **raw.get("columns", {})},
    }


def new_campaign(cdir: Path, name: Optional[str] = None) -> Path:
    cdir = Path(cdir)
    (cdir / "photos").mkdir(parents=True, exist_ok=True)
    path = cdir / "campaign.toml"
    if path.exists():
        raise CampaignError(f"{path} already exists")
    path.write_text(TEMPLATE.format(name=name or cdir.name))
    return path


def judge_id(cfg: dict) -> str:
    j = cfg["judge"]
    return f"{j['model']}@{'4bit' if j['load_in_4bit'] else 'fp16'}"


def store_for(cdir: Path) -> Store:
    return Store(Path(cdir) / "store.sqlite")


# -- photos ----------------------------------------------------------------------------

def discover_photos(cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Returns (photos: folio_id, path) and a list of issues. Never silently drops."""
    issues: list[dict] = []
    if cfg["manifest"]:
        m = pd.read_csv(cfg["manifest"], dtype=str)
        cols = {c.lower(): c for c in m.columns}
        if "parcel_id" not in cols or "path" not in cols:
            raise CampaignError(f"manifest needs columns parcel_id, path; has {list(m.columns)}")
        base = Path(cfg["manifest"]).parent
        rows = [(str(r[cols["parcel_id"]]).strip(), (base / str(r[cols["path"]])).resolve())
                for _, r in m.iterrows()]
    else:
        pdir = cfg["photos"]
        if not pdir or not pdir.is_dir():
            raise CampaignError(f"photo folder {pdir} not found")
        rows = [(p.stem.strip(), p.resolve()) for p in sorted(pdir.iterdir())
                if p.is_file() and p.suffix.lower() in PHOTO_EXT]
        others = [p.name for p in pdir.iterdir() if p.is_file() and p.suffix.lower() not in PHOTO_EXT]
        for name in others[:200]:
            issues.append({"parcel_id": "", "file": name, "issue": "not a photo (skipped)"})
    seen: dict = {}
    keep = []
    for pid, path in rows:
        if not ID_RE.match(pid):
            issues.append({"parcel_id": pid, "file": str(path),
                           "issue": "name doesn't look like a parcel id (spaces or symbols); skipped"})
            continue
        if not path.exists():
            issues.append({"parcel_id": pid, "file": str(path), "issue": "file missing; skipped"})
            continue
        if pid in seen:
            issues.append({"parcel_id": pid, "file": str(path),
                           "issue": f"second photo for this parcel; kept {Path(seen[pid]).name}"})
            continue
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.verify()
        except Exception as e:
            issues.append({"parcel_id": pid, "file": str(path), "issue": f"unreadable image ({type(e).__name__}); skipped"})
            continue
        seen[pid] = str(path)
        keep.append({"folio_id": pid, "path": str(path)})
    return pd.DataFrame(keep, columns=["folio_id", "path"]), issues


# -- CAMA seed -------------------------------------------------------------------------

def load_campaign_seed(cfg: dict, photos: pd.DataFrame) -> pd.DataFrame:
    from .seed import load_seed
    paths = {"seed_file": cfg["seed"], "photo_dir": cfg["photos"] or cfg["dir"], "photo_manifest": None}
    seed = load_seed({"columns": cfg["columns"], "paths": paths}, hash_photos=False)
    have = dict(zip(photos.folio_id, photos.path))
    seed["has_photo"] = seed.folio_id.isin(have)
    return seed


def cells_and_warm(seed: pd.DataFrame) -> pd.DataFrame:
    """Matchmaking only. Cell = grade x build decade (finding 14); warm = grade z-score x 0.5."""
    out = seed[["folio_id"]].copy()
    g = pd.to_numeric(seed.get("grade_rank"), errors="coerce")
    yb = pd.to_numeric(seed.get("year_built"), errors="coerce")
    dec = (yb // 10 * 10)
    out["cell"] = [f"g{a:g}|{int(b)}s" if pd.notna(a) and pd.notna(b) else None for a, b in zip(g, dec)]
    sd = g.std()
    out["warm"] = ((g - g.mean()) / sd * 0.5) if sd and sd > 0 else np.nan
    return out


# -- init --------------------------------------------------------------------------------

def init_campaign(cdir: Path, log=print) -> dict:
    cfg = read_config(cdir)
    out_dir = cfg["dir"] / "outputs"
    out_dir.mkdir(exist_ok=True)
    scales = load_scales(cfg["scales_file"])
    if cfg["scale"] not in scales:
        raise CampaignError(f"unknown scale {cfg['scale']!r}; scales file has {', '.join(scales)}")
    sc = scales[cfg["scale"]]
    scr = None
    if cfg["screen"]:
        screens = load_screens(cfg["scales_file"])
        if cfg["screen"] not in screens:
            raise CampaignError(f"unknown screen {cfg['screen']!r}; scales file has {', '.join(screens) or 'none'}")
        scr = screens[cfg["screen"]]

    photos, issues = discover_photos(cfg)
    if len(photos) < 4:
        raise CampaignError(f"only {len(photos)} usable photos; need at least 4")
    store = store_for(cfg["dir"])
    lines = [f"campaign {cfg['name']}: {cfg['dir']}"]

    mode = "cama" if cfg["seed"] else "photos-only"
    pool = photos.copy()
    if mode == "cama":
        seed = load_campaign_seed(cfg, photos)
        snap = store.snapshot_seed(seed.drop(columns=["has_photo"]), cfg["seed"], cfg["columns"])
        in_seed = set(seed.folio_id)
        no_cama = sorted(set(photos.folio_id) - in_seed)
        for pid in no_cama[:500]:
            issues.append({"parcel_id": pid, "file": "", "issue": "photo has no row in the CAMA extract (kept, no cell)"})
        cw = cells_and_warm(seed)
        pool = pool.merge(cw, on="folio_id", how="left").merge(
            seed[["folio_id", "grade_rank"]], on="folio_id", how="left")
        lines.append(f"mode: CAMA-seeded (seed snapshot {snap}); {len(seed):,} extract rows, "
                     f"{seed.has_photo.sum():,} with a photo; {len(no_cama)} photos not in the extract; "
                     f"{pool.cell.notna().sum():,} photos with a matchmaking cell "
                     f"({pool.cell.nunique()} cells)")
    else:
        lines.append("mode: photos-only (no CAMA extract); scores rank the photos against each other")

    # hash every photo once, so duplicates across parcels are visible before any GPU time
    pool["photo_sha256"] = [sha256_file(p) for p in pool.path]
    dup = pool.groupby("photo_sha256").folio_id.transform("count")
    for r in pool[dup > 1].itertuples():
        issues.append({"parcel_id": r.folio_id, "file": r.path,
                       "issue": f"same image as {int(dup[r.Index]) - 1} other parcel(s); scored as one"})

    if cfg["sample"] and cfg["sample"] < len(pool):
        rng = np.random.default_rng(cfg["rng_seed"])
        if mode == "cama" and pool.get("grade_rank") is not None and pool.grade_rank.notna().any():
            from .design import sample_images
            s = pool.assign(has_photo=True)
            n_grades = max(int(s.grade_rank.nunique()), 1)
            # the default 20-per-grade floor overshoots small samples; scale it
            floor = min(20, max(1, cfg["sample"] // (2 * n_grades)))
            pool = sample_images(s, cfg["sample"], min_per_grade=floor, rng_seed=cfg["rng_seed"])
            if len(pool) > cfg["sample"]:
                pool = pool.sample(cfg["sample"], random_state=cfg["rng_seed"])
            how = "stratified by grade"
        else:
            pool = pool.iloc[rng.permutation(len(pool))[: cfg["sample"]]]
            how = "uniform random"
        lines.append(f"sample: {len(pool):,} of {len(photos):,} photos ({how}, rng_seed {cfg['rng_seed']})")
    else:
        lines.append(f"sample: all {len(pool):,} usable photos")

    j = cfg["judge"]
    prompt_id = store.register_prompt(sc.name, sc.version, sc.text)
    screen_pid = store.register_prompt(scr.name, scr.version, scr.text) if scr else None
    spec = CampaignSpec(
        campaign_id=cfg["name"], scale=sc.name, prompt_id=prompt_id, polarity=sc.polarity,
        judge_id=judge_id(cfg), layout=cfg["layout"], max_pixels=j["max_pixels"], menu="AB",
        screen_prompt_id=screen_pid, rng_seed=cfg["rng_seed"],
        batch_size=int(cfg["scheduler"].get("batch_size", 200)),
        max_calls=cfg["budget"]["max_calls"], max_gpu_hours=cfg["budget"]["max_gpu_hours"],
        min_gain=cfg["budget"]["min_gain"], target_mean_se=cfg["budget"]["target_mean_se"],
        scheduler={k: v for k, v in cfg["scheduler"].items() if k != "batch_size"})
    try:
        added = create_campaign(store, spec, pool[[c for c in ("folio_id", "path", "cell", "warm") if c in pool]])
    except PinMismatch as e:
        raise CampaignError(str(e)) from e
    n_total = store.conn.execute("SELECT count(*) FROM campaign_photos WHERE campaign_id=?",
                                 (cfg["name"],)).fetchone()[0]
    prof = PROFILES[cfg["profile"]]
    lines.append(f"judge: profile {cfg['profile']} ({prof['status']}) = {spec.judge_id}, "
                 f"max_pixels {spec.max_pixels}; scale {prompt_id}" + (f"; screen {screen_pid}" if screen_pid else ""))
    est_calls = spec.max_calls or int(n_total * 8 / 2)
    lines.append(f"photos registered: {added:,} new, {n_total:,} in the campaign")
    dur = lambda s: f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min" if s >= 60 else "under a minute"
    lines.append(f"estimate: ~{est_calls:,} pair calls (k ~ 8 per photo) at ~2.4 s each on the standard "
                 f"profile = ~{dur(est_calls * 2.4)} of GPU time, plus ~{dur(n_total * 1.0)} of screens")
    lines.append(f"issues: {len(issues)} (see outputs/photo_issues.csv)" if issues else "issues: none")
    issues_df = pd.DataFrame(issues, columns=["parcel_id", "file", "issue"])
    issues_df.to_csv(out_dir / "photo_issues.csv", index=False)
    if issues:
        for k, v in issues_df.issue.str.replace(r"\(.*\)|;.*$", "", regex=True).str.strip().value_counts().items():
            lines.append(f"  {v:5d}  {k}")
    report = "\n".join(lines)
    (out_dir / "init_report.txt").write_text(report + "\n")
    log(report)
    return {"spec": asdict(spec), "photos": n_total, "added": added, "issues": len(issues), "mode": mode}


# -- run ----------------------------------------------------------------------------------

def real_adapters(cfg: dict, store: Store, spec: CampaignSpec):
    """RecordingJudge / RecordingScreen for the campaign's pinned model. The
    model loads on the first call that isn't already in the store."""
    from .recording import RecordingJudge
    from .runtime import RecordingPairCaller, RecordingScreener
    from .screen import RecordingScreen
    j = cfg["judge"]

    holder: dict = {}

    def make():
        if "judge" not in holder:                   # one model shared by pairs and screens
            from .pair_judge import PairJudge
            holder["judge"] = PairJudge(max_pixels=j["max_pixels"], model_id=j["model"],
                                        load_in_4bit=j["load_in_4bit"])
        return holder["judge"]

    scales = load_scales(cfg["scales_file"])
    rec = RecordingJudge(store, scales[spec.scale], None, spec.judge_id, judge_factory=make,
                         max_pixels=spec.max_pixels, source="eig")
    caller = RecordingPairCaller(rec, menu=spec.menu, layout=spec.layout)
    screener = None
    if spec.screen_prompt_id:
        scr = load_screens(cfg["scales_file"])[cfg["screen"]]
        screener = RecordingScreener(RecordingScreen(store, scr, None, spec.judge_id,
                                                     judge_factory=make, max_pixels=spec.max_pixels))

    def release_all():
        holder.pop("judge", None)

    for a in (caller, screener):
        if a is not None:
            inner = a.release
            a.release = lambda inner=inner: (release_all(), inner())
    return caller, screener


def run_campaign(cdir: Path, caller=None, screener=None, max_calls=None, max_gpu_hours=None,
                 log=print, poll_seconds: float = 1.0) -> str:
    cfg = read_config(cdir)
    store = store_for(cfg["dir"])
    spec = load_spec(store, cfg["name"])
    if spec is None:
        raise CampaignError(f"campaign {cfg['name']!r} isn't initialized; run campaign-init first")
    if max_calls is not None or max_gpu_hours is not None:
        spec.max_calls = max_calls if max_calls is not None else spec.max_calls
        spec.max_gpu_hours = max_gpu_hours if max_gpu_hours is not None else spec.max_gpu_hours
        save_spec(store, spec)
    if caller is None:
        caller, screener = real_adapters(cfg, store, spec)
    runner = Runner(store, cfg["name"], caller, screener, log=log, poll_seconds=poll_seconds)
    return runner.run()


DESIGN_SOURCES = ("bootstrap", "random", "swap")


def import_judgments(cdir: Path, src_path: Path, sources=DESIGN_SOURCES,
                     include_screens: bool = True, log=print) -> dict:
    """Copy model judgments from another store into a campaign.

    Only rows that match everything the campaign pins are copied: scale,
    prompt (and its exact text), judge, layout, max_pixels, menu, and for
    screens the screen prompt. Photos are matched by content hash, so a
    judgment follows the image regardless of file name; rows are recorded
    under the campaign's parcel id for that image. `sources` filters the
    comparison source column (None = every source except photo_dup).

    Imported rows go under a run of kind 'import', so they inform the fit and
    the planner but do not count against the campaign's call budget.
    Idempotent: the store's unique index skips rows already present."""
    cfg = read_config(cdir)
    store = store_for(cfg["dir"])
    spec = load_spec(store, cfg["name"])
    if spec is None:
        raise CampaignError(f"campaign {cfg['name']!r} isn't initialized; run campaign-init first")
    src_path = Path(src_path).resolve()
    if src_path == store.path.resolve():
        raise CampaignError("source and campaign store are the same file")
    if not src_path.exists():
        raise CampaignError(f"{src_path} not found")
    src = Store(src_path)

    def prompt_sha(st, pid):
        row = st.conn.execute("SELECT sha256 FROM prompts WHERE prompt_id=?", (pid,)).fetchone()
        return row["sha256"] if row else None

    for pid in filter(None, (spec.prompt_id, spec.screen_prompt_id if include_screens else None)):
        a, b = prompt_sha(store, pid), prompt_sha(src, pid)
        if b is None:
            raise CampaignError(f"{src_path.name} has no prompt {pid}")
        if a != b:
            raise CampaignError(f"prompt {pid} has different text in {src_path.name}; refusing to import "
                                f"(the logits would not be answers to this campaign's question)")

    folio_by_sha = {r["photo_sha256"]: r["folio_id"] for r in store.conn.execute(
        "SELECT photo_sha256, min(folio_id) AS folio_id FROM campaign_photos WHERE campaign_id=? "
        "GROUP BY photo_sha256", (cfg["name"],))}
    shas = set(folio_by_sha)

    c = src.comparisons(scale=spec.scale, prompt_id=spec.prompt_id, judge_type="model",
                        where="judge_id=? AND layout IS ? AND max_pixels IS ? AND menu=? AND source != 'photo_dup'",
                        params=(spec.judge_id, spec.layout, spec.max_pixels, spec.menu))
    n_src = len(c)
    if sources:
        c = c[c.source.isin(list(sources))]
    c = c[c.photo_first.isin(shas) & c.photo_second.isin(shas)]
    # one row per ordered image pair (shared photos appear once per folio pair upstream)
    c = c.drop_duplicates(["photo_first", "photo_second"])

    run_id = store.start_run("import", {"from": str(src_path), "sources": list(sources or []),
                                        "campaign": cfg["name"]},
                             note=f"import into {cfg['name']}")
    added = 0
    for r in c.itertuples(index=False):
        logits = {"first": r.logit_a, "second": r.logit_b, "both": r.logit_c, "neither": r.logit_d}
        logits = {k: (None if pd.isna(v) else float(v)) for k, v in logits.items()}
        new = store.add_model_comparison(
            run_id=run_id, scale=spec.scale, prompt_id=spec.prompt_id,
            folio_first=folio_by_sha[r.photo_first], folio_second=folio_by_sha[r.photo_second],
            photo_first=r.photo_first, photo_second=r.photo_second, judge_id=spec.judge_id,
            layout=spec.layout, max_pixels=spec.max_pixels, menu=spec.menu, logits=logits,
            seconds=None if pd.isna(r.seconds) else float(r.seconds), source=r.source,
            priority=None if pd.isna(r.priority) else float(r.priority))
        added += new is not None

    s_added = s_match = 0
    if include_screens and spec.screen_prompt_id:
        sc = src.screens(prompt_id=spec.screen_prompt_id)
        if not sc.empty:
            sc = sc[(sc.judge_id == spec.judge_id) & (sc.max_pixels.fillna(-1) == (spec.max_pixels or -1))
                    & sc.photo_sha256.isin(shas)].drop_duplicates("photo_sha256")
            s_match = len(sc)
            for r in sc.itertuples(index=False):
                new = store.add_screen(run_id=run_id, prompt_id=spec.screen_prompt_id,
                                       folio_id=folio_by_sha[r.photo_sha256], photo_sha256=r.photo_sha256,
                                       judge_id=spec.judge_id, max_pixels=spec.max_pixels,
                                       logit_yes=r.logit_yes, logit_no=r.logit_no, seconds=r.seconds)
                s_added += new is not None

    photos_touched = len(set(c.photo_first) | set(c.photo_second))
    out = {"source_rows_pinned": n_src, "matching": len(c), "imported": added,
           "already_present": len(c) - added, "photos_covered": photos_touched,
           "campaign_photos": len(shas), "screens_matching": s_match, "screens_imported": s_added,
           "run_id": run_id}
    store.conn.execute(
        "INSERT INTO run_events (campaign_id, run_id, created_at, event, detail_json) VALUES (?,?,?,?,?)",
        (cfg["name"], run_id, _now(), "import",
         json.dumps({**out, "from": str(src_path)})))
    store.conn.commit()
    log(f"import into {cfg['name']} from {src_path.name}: {n_src:,} pinned rows in the source "
        f"({spec.prompt_id}, {spec.judge_id}, max_pixels {spec.max_pixels}); "
        f"{len(c):,} match the campaign's photos" + (f" and sources {','.join(sources)}" if sources else "")
        + f"; {added:,} imported, {len(c) - added:,} already present; "
        f"{photos_touched:,} of {len(shas):,} campaign photos covered; "
        f"screens {s_added:,} imported of {s_match:,} matching")
    return out


def resolve(target: str, default_store) -> tuple[Store, str]:
    """A campaign directory, or a campaign name in the default store."""
    p = Path(target)
    if (p / "campaign.toml").exists():
        cfg = read_config(p)
        return store_for(p), cfg["name"]
    return Store(default_store), target
