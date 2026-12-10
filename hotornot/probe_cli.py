"""CLI for probes and the pilot.

Ad hoc (free-text question, CSV output only):
  one         two images (paths or FolioIDs) + -q question, both orders
  make-pairs  labeled pairs from a decision_cv_model crosscheck CSV
  run         swap-test a pairs CSV (-q questions come from the CSV)
  summarize   re-print the summary for a results CSV

Scales (question from scales.toml, every call recorded in the SQLite store,
repeats answered from the store without touching the GPU):
  seed         load the seed extract (hotornot.toml [columns]) into the store
  pilot-pairs  build the pilot pair file (gap / control / crossed / same-age)
  one --scale  /  run --scale   as above, but for a registered scale
  report       slot bias, content signal, CAMA correlations, within-grade table
  copy-prompt  reuse stored results of an identical prompt under another scale
  fit          HodgeRank / Bradley-Terry scores per image, validated against the seed
  design       connected comparison design: bootstrap regular graph + top-up + swaps
  run-design   judge a design file (one order per row), recorded to the store
  screen       single-image yes/no photo screen (e.g. visible) on folios or a CSV;
               with fit --screen, a second pass that skips unusable photos in the
               disagreement list and pulls up the next most confident ones

Pilot, end to end:
  python -m hotornot.probe_cli seed
  python -m hotornot.probe_cli pilot-pairs
  python -m hotornot.probe_cli run --scale quality   --pairs data/pilot_pairs.csv
  python -m hotornot.probe_cli run --scale condition --pairs data/pilot_pairs.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .probe import (
    DEFAULT_PHOTO_DIR,
    build_pairs_from_crosscheck,
    run_pairs,
    summarize,
    swap_test,
)


def _load_cfg(args):
    from .config import load_config, load_scales
    return load_config(args.config), load_scales(args.scales)


def _model_judge_factory(args):
    def make():
        # Imported lazily so seed / pilot-pairs / summarize / cached runs don't need torch.
        from .pair_judge import PairJudge
        return PairJudge(max_pixels=args.max_pixels or None, model_id=args.model,
                         load_in_4bit=not args.no_4bit)
    return make


def _judge(args, scale_name=None, source="probe"):
    """Plain PairJudge for ad hoc questions; RecordingJudge for scales."""
    if not scale_name:
        return _model_judge_factory(args)()
    from .recording import RecordingJudge
    from .store import Store
    cfg, scales = _load_cfg(args)
    if scale_name not in scales:
        raise SystemExit(f"unknown scale {scale_name!r}; scales.toml has: {', '.join(scales)}")
    store = Store(args.store or cfg["paths"]["store"])
    run_id = store.start_run("probe", {k: v for k, v in vars(args).items() if k != "func"})
    judge_id = f"{args.model}@{'fp16' if args.no_4bit else '4bit'}"
    return RecordingJudge(store, scales[scale_name], run_id, judge_id,
                          judge_factory=_model_judge_factory(args),
                          max_pixels=args.max_pixels or None, source=source)


def _screen_judge(args, store, screen_name):
    """A RecordingScreen for a screen from scales.toml (model loads on first miss)."""
    from .config import load_screens
    from .screen import RecordingScreen
    screens = load_screens(args.scales)
    if screen_name not in screens:
        raise SystemExit(f"unknown screen {screen_name!r}; scales.toml has: {', '.join(screens) or 'none'}")
    scr = screens[screen_name]
    run_id = store.start_run("screen", {k: v for k, v in vars(args).items() if k != "func"})
    judge_id = f"{args.model}@{'fp16' if args.no_4bit else '4bit'}"
    rec = RecordingScreen(store, scr, run_id, judge_id,
                          judge_factory=_model_judge_factory(args),
                          max_pixels=args.max_pixels or None)
    return scr, rec


def _resolve_defaults(args):
    """Scale runs default to the project config: question-first layout, photo dir."""
    if getattr(args, "scale", None):
        cfg, _ = _load_cfg(args)
        if args.layout is None:
            args.layout = cfg.get("judge", {}).get("layout", "question-first")
        if args.photo_dir is None:
            args.photo_dir = cfg["paths"]["photo_dir"]
    args.layout = args.layout or "images-first"
    args.photo_dir = args.photo_dir or DEFAULT_PHOTO_DIR


def _add_model_args(p):
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--max-pixels", type=int, default=1280 * 28 * 28,
                   help="Downscale each image to at most this many pixels (0 = no limit).")
    p.add_argument("--both-neither", action="store_true",
                   help="Add 'Both' and 'Neither' to the menu (A/B/C/D).")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--layout", choices=["images-first", "question-first"], default=None,
                   help="default: question-first for --scale (hotornot.toml), else images-first")
    p.add_argument("--photo-dir", type=Path, default=None)
    p.add_argument("--scale", default=None, help="a scale from scales.toml (records to the store)")
    p.add_argument("--store", type=Path, default=None, help="override [paths].store")


def _print_summary(results: pd.DataFrame):
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 180):
        print("\n" + summarize(results).to_string())



def _campaign_cmd(args, log) -> dict:
    """Campaign and analysis commands. Returns the JSON payload; prints the human
    version through `log` (stderr when --json)."""
    from .campaign import import_judgments, init_campaign, new_campaign, resolve, run_campaign

    if args.cmd == "campaign-new":
        path = new_campaign(args.dir, args.name)
        log(f"wrote {path}\nput photos named <parcel id>.jpg in {args.dir / 'photos'}, "
            f"edit campaign.toml, then run campaign-init {args.dir}")
        return {"config": str(path), "photos_dir": str(args.dir / "photos")}
    if args.cmd == "campaign-init":
        return init_campaign(args.dir, log=log)
    if args.cmd == "campaign-import":
        srcs = None if args.sources == "all" else [s.strip() for s in args.sources.split(",") if s.strip()]
        return import_judgments(args.dir, args.src, srcs, not args.no_screens, log=log)
    if args.cmd == "campaign-run":
        from .campaign import read_config, store_for
        from .runtime import load_spec, usage
        reason = run_campaign(args.dir, max_calls=args.max_calls, max_gpu_hours=args.hours, log=log)
        cfg = read_config(args.dir)
        store = store_for(args.dir)
        return {"reason": reason, "usage": usage(store, load_spec(store, cfg["name"]))}
    if args.cmd == "analyze":
        return _analyze(args, log)
    if args.cmd == "campaign-scores":
        from .service import export_scores_csv
        d = Path(args.dir).resolve()
        out = export_scores_csv(d.parent, d.name, args.out)
        log(f"wrote {out['parcels']:,} parcels to {out['file']}\n"
            f"  {out['ranked']:,} ranked, {out['not_comparable_yet']:,} not comparable yet, "
            f"{out['not_compared_yet']:,} not compared yet; from {out['comparisons']:,} comparisons\n"
            f"  {out['note']}")
        return out
    if args.cmd == "doctor":
        from .doctor import diagnose, report
        d = diagnose()
        log(report(d))
        return d
    if args.cmd == "selftest":
        from .selftest import default_checkset, run_selftest
        cs = args.checkset or default_checkset()
        if cs is None:
            raise LookupError("no check set is bundled with this install; pass --checkset FOLDER")
        out = run_selftest(cs, args.profile, out_dir=args.out, log=log)
        if args.record_reference:
            from .selftest import record_reference
            record_reference(cs, out)
            log(f"recorded as the {args.profile} reference in {cs / 'manifest.json'}")
        if not out["passed"]:
            out["_exit"] = 1
        return out
    if args.cmd == "fetch-weights":
        from huggingface_hub import snapshot_download
        from .campaign import PROFILES
        if args.profile not in PROFILES:
            raise LookupError(f"unknown profile {args.profile!r}; one of {', '.join(PROFILES)}")
        model = PROFILES[args.profile]["model"]
        log(f"fetching {model} (skipped if already cached) ...")
        path = snapshot_download(model)
        log(f"ready: {path}")
        return {"profile": args.profile, "model": model, "path": str(path)}
    if args.cmd == "checkset-build":
        from .selftest import build_checkset
        ung = tuple(x.strip() for x in args.ungated.split(",") if x.strip())
        m = build_checkset(args.candidates, args.out, args.version, ung)
        log(f"wrote {len(m['photos'])} photos + manifest.json to {args.out} "
            f"(groups: {', '.join(f'{g}{'' if s['gated'] else ' (ungated)'}' for g, s in m['groups'].items())})")
        return {"out": str(args.out), **m}

    from .runtime import load_spec, send_control, status
    cfg, _ = _load_cfg(args)
    store, campaign = resolve(args.campaign, args.store or cfg["paths"]["store"])
    if load_spec(store, campaign) is None:
        raise LookupError(f"no campaign {campaign!r} in {store.path}")
    if args.cmd == "campaign-control":
        extra = {"release_gpu": True} if args.release_gpu else {}
        cid = send_control(store, campaign, args.command, origin="cli", **extra)
        log(f"sent {args.command} to {campaign} (control {cid}); the loop applies it after the call in flight")
        return {"campaign": campaign, "command": args.command, "control_id": cid, **extra}
    st = status(store, campaign)
    hb, u = st["heartbeat"] or {}, st["usage"]
    log(f"{campaign}: {st['photos']} photos, {st['spec']['prompt_id']} via {st['spec']['judge_id']}")
    log(f"  state {hb.get('state', 'never run')}, phase {hb.get('phase', '-')}, "
        f"updated {hb.get('updated_at', '-')}")
    log(f"  used {u['pair_calls']} pair calls, {u['screen_calls']} screens, {u['gpu_hours']:.2f} GPU h; "
        f"budget calls {st['spec']['max_calls']}, hours {st['spec']['max_gpu_hours']}")
    if hb.get("mean_se") is not None:
        log(f"  mean SE {hb['mean_se']:.3f}, best gain {hb.get('best_gain')}, "
            f"{hb.get('calls_per_hour')} calls/h, ETA {hb.get('eta_seconds')} s")
    for e in st["recent_events"][:5]:
        log(f"  {e['created_at']}  {e['event']}")
    return st


def _analyze(args, log) -> dict:
    from . import analysis as A
    from .campaign import read_config, store_for
    cfg = read_config(args.dir)
    store = store_for(args.dir)
    cd = A.CampaignData(store, cfg["name"])
    split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]
    need = {"groups": "--by", "head-to-head": "--by", "merge-candidates": "--by",
            "compare-groupings": "--by", "hierarchy": "--levels"}[args.tool]
    cols = split(args.levels if args.tool == "hierarchy" else args.by)
    if not cols:
        raise A.AnalysisError(f"analyze {args.tool} needs {need}")
    load = list(dict.fromkeys(cols + ([args.within] if args.within else [])))
    groups = A.load_groups(store, load, args.groups_file)
    gs = groups.set_index("folio_id")
    if args.tool == "groups":
        res = A.group_summary(cd, gs[cols[0]], cols[0])
    elif args.tool == "head-to-head":
        res = A.head_to_head(cd, gs[cols[0]], cols[0], args.min_n)
    elif args.tool == "compare-groupings":
        res = A.compare_groupings(cd, groups, cols)
    elif args.tool == "merge-candidates":
        res = A.merge_candidates(cd, groups, cols[0], args.within, args.p_min)
    else:
        res = A.hierarchy(cd, groups, cols)
    stem = f"analysis_{args.tool}_{'-'.join(load)}"
    paths = A.write_outputs(res, cfg["dir"] / "outputs", stem)
    log(A.text_report(res, args.top))
    log("\nwrote " + ", ".join(str(q) for q in paths))
    return {**res, "outputs": [str(q) for q in paths]}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None, help="hotornot.toml (default: repo root)")
    ap.add_argument("--scales", type=Path, default=None, help="scales.toml (default: repo root)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("one", help="ad hoc pair, both orders")
    p1.add_argument("--a", required=True, help="image path or FolioID")
    p1.add_argument("--b", required=True, help="image path or FolioID")
    p1.add_argument("-q", "--question", default=None, help="free-text question (or use --scale)")
    p1.add_argument("--single", metavar="YES_NO_QUESTION",
                    help='also ask each photo alone, e.g. "Is this house painted red?"')
    _add_model_args(p1)

    p2 = sub.add_parser("make-pairs", help="labeled pairs from a crosscheck CSV")
    p2.add_argument("--crosscheck", type=Path, required=True)
    p2.add_argument("--positive", required=True, help="CAMA label that has the trait")
    p2.add_argument("--negative", required=True, help="CAMA label that lacks it")
    p2.add_argument("-q", "--question", required=True)
    p2.add_argument("--n", type=int, default=50, help="informative (positive vs negative) pairs")
    p2.add_argument("--controls", type=int, default=20, help="same-class control pairs")
    p2.add_argument("--min-prob", type=float, default=0.0)
    p2.add_argument("--include-disagreements", action="store_true",
                    help="don't require CAMA and the single-image classifier to agree")
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--photo-dir", type=Path, default=DEFAULT_PHOTO_DIR)
    p2.add_argument("--out", type=Path, required=True)

    p3 = sub.add_parser("run", help="swap-test a pairs CSV")
    p3.add_argument("--pairs", type=Path, required=True)
    p3.add_argument("--out", type=Path, default=None,
                    help="results CSV (default with --scale: data/results_<pairs>_<prompt_id>.csv)")
    p3.add_argument("--limit", type=int, default=0)
    p3.add_argument("--kind", action="append", default=None, help="only these pair kinds (repeatable)")
    _add_model_args(p3)

    p4 = sub.add_parser("summarize", help="summary of a results CSV")
    p4.add_argument("results", type=Path)

    p5 = sub.add_parser("seed", help="load the seed extract into the store")
    p5.add_argument("--store", type=Path, default=None)

    p7 = sub.add_parser("report", help="slot / content / within-grade read-out from the store")
    p7.add_argument("scales_to_report", nargs="*", metavar="SCALE", help="default: every scale with data")
    p7.add_argument("--store", type=Path, default=None)
    p7.add_argument("--temperature", type=float, default=1.0)

    p8 = sub.add_parser("copy-prompt", help="reuse results of an identical prompt under another scale")
    p8.add_argument("from_prompt", help='e.g. "condition_neg.v1"')
    p8.add_argument("to_scale", help="scale whose CURRENT version has the identical text")
    p8.add_argument("--store", type=Path, default=None)

    p9 = sub.add_parser("fit", help="fit scores for a scale from the store")
    p9.add_argument("scale_name", metavar="SCALE")
    p9.add_argument("--method", choices=["hodge", "bt"], default="hodge")
    p9.add_argument("--tau", type=float, default=3.0, help="prior SD of scores (logits)")
    p9.add_argument("--temperature", type=float, default=1.0, help="bt only")
    p9.add_argument("--pool", action="append", default=[], metavar="PROMPT_ID",
                    help="also pool another prompt of the same construct (own home advantage)")
    p9.add_argument("--min-component", type=int, default=10,
                    help="validate only within components of at least this many images")
    p9.add_argument("--save", action="store_true", help="store the fit in fits / fit_scores")
    p9.add_argument("--store", type=Path, default=None)
    p9.add_argument("--sources", default=None,
                    help="only these comparison sources, e.g. bootstrap,random,swap (the design run)")
    p9.add_argument("--split-half", action="store_true", help="split-half reliability")
    p9.add_argument("--disagreements", type=int, default=0, metavar="N",
                    help="write the N biggest within-grade disagreements with the label to a CSV")
    p9.add_argument("--screen", default=None, metavar="SCREEN",
                    help="second pass over the disagreements with this photo screen from "
                         "scales.toml (e.g. visible): flagged photos are kept but don't count, "
                         "so the list extends until N clean disagreements")
    p9.add_argument("--screen-threshold", type=float, default=None,
                    help="flag photos with P(yes) below this (default: the screen's threshold)")
    p9.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="for --screen")
    p9.add_argument("--no-4bit", action="store_true", help="for --screen")
    p9.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="for --screen")

    p10 = sub.add_parser("design", help="connected comparison design (bootstrap + random top-up + swaps)")
    p10.add_argument("--n", type=int, default=500, help="images")
    p10.add_argument("--k", type=float, default=8, help="mean comparisons per image (unique pairs)")
    p10.add_argument("--r", type=int, default=3, help="degree of the random regular bootstrap graph")
    p10.add_argument("--swap-frac", type=float, default=0.10)
    p10.add_argument("--min-per-grade", type=int, default=20)
    p10.add_argument("--seed", type=int, default=0)
    p10.add_argument("--out", type=Path, default=None, help="default: data/design_n<N>_k<K>.csv")

    p11 = sub.add_parser("run-design", help="judge a design file, one call per row, recorded to the store")
    p11.add_argument("--design", type=Path, required=True)
    p11.add_argument("--limit", type=int, default=0)
    _add_model_args(p11)

    p12 = sub.add_parser("screen", help="yes/no photo screen (e.g. visible) on folios or a CSV")
    p12.add_argument("screen_name", metavar="SCREEN", help="a screen from scales.toml")
    p12.add_argument("--folios", nargs="*", default=[], help="FolioIDs (photo = <id>.jpg)")
    p12.add_argument("--csv", type=Path, default=None,
                     help="screen every folio in this CSV (e.g. a disagreements file)")
    p12.add_argument("--col", default="folio_id", help="folio column in --csv")
    p12.add_argument("--threshold", type=float, default=None,
                     help="flag photos with P(yes) below this (default: the screen's threshold)")
    p12.add_argument("--out", type=Path, default=None,
                     help="results CSV (default with --csv: <csv>_screened.csv)")
    p12.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p12.add_argument("--no-4bit", action="store_true")
    p12.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    p12.add_argument("--photo-dir", type=Path, default=None)
    p12.add_argument("--store", type=Path, default=None)

    p6 = sub.add_parser("pilot-pairs", help="build the pilot pair file from the seed")
    p6.add_argument("--out", type=Path, default=None, help="default: data/pilot_pairs.csv")

    p13 = sub.add_parser("sample", help="Stage A validity sample: stratified on the renovation "
                                        "gap + distress + raised top-ups (SPEC finding 14)")
    p13.add_argument("--band-counts", default="150,150,250,250,100",
                     help="folios per gap band 0, 1-5, 6-15, 16-30, 31+ (default: %(default)s)")
    p13.add_argument("--distress", type=int, default=50, help="extra folios with low percent good")
    p13.add_argument("--distress-below", type=float, default=0.40)
    p13.add_argument("--raised", type=int, default=50, help="extra raised/stilt folios (raised_proxy)")
    p13.add_argument("--nbhd-cap", type=int, default=4, help="max folios per neighborhood group")
    p13.add_argument("--seed", type=int, default=0)
    p13.add_argument("--out", type=Path, default=None, help="default: data/stage_a_sample.csv")

    # -- campaigns (the runtime). Every command takes --json: stdout is then one JSON
    # document ({"ok": true, ...} or {"ok": false, "error": ...}) and logs go to stderr.
    def jflag(p):
        p.add_argument("--json", action="store_true", help="machine-readable output on stdout")
        return p

    p16 = jflag(sub.add_parser("campaign-new", help="create a campaign folder with a campaign.toml template"))
    p16.add_argument("dir", type=Path)
    p16.add_argument("--name", default=None)
    p17 = jflag(sub.add_parser("campaign-init", help="validate photos (+ optional CAMA), draw the sample, "
                                                     "register the campaign"))
    p17.add_argument("dir", type=Path)
    p18 = jflag(sub.add_parser("campaign-run", help="run a campaign until a stopping rule, stop, or Ctrl-C"))
    p18.add_argument("dir", type=Path)
    p18.add_argument("--max-calls", type=int, default=None, help="override the call budget")
    p18.add_argument("--hours", type=float, default=None, help="override the GPU-hour budget")
    p19 = jflag(sub.add_parser("campaign-import", help="copy matching judgments (same judge, prompt, "
                                                       "resolution) from another store into a campaign"))
    p19.add_argument("dir", type=Path)
    p19.add_argument("--from", dest="src", type=Path, required=True, help="source store.sqlite")
    p19.add_argument("--sources", default="bootstrap,random,swap",
                     help="comparison sources to copy, or 'all' (default: %(default)s, the design run)")
    p19.add_argument("--no-screens", action="store_true")
    p14 = jflag(sub.add_parser("campaign-control", help="pause / resume / stop / drain a running campaign"))
    p14.add_argument("campaign", help="campaign folder, or a campaign name in --store")
    p14.add_argument("command", choices=["pause", "resume", "stop", "drain"])
    p14.add_argument("--release-gpu", action="store_true", help="with pause: unload the model")
    p14.add_argument("--store", type=Path, default=None)
    p15 = jflag(sub.add_parser("campaign-status", help="spec, usage, heartbeat and recent events"))
    p15.add_argument("campaign", help="campaign folder, or a campaign name in --store")
    p15.add_argument("--store", type=Path, default=None)
    p25 = jflag(sub.add_parser("campaign-scores", help="export every parcel's score to CSV "
                                                       "(rank, SE, status, CAMA columns, photo file)"))
    p25.add_argument("dir", type=Path, help="campaign folder")
    p25.add_argument("--out", type=Path, default=None,
                     help="CSV path (default: the campaign's outputs folder, timestamped)")
    p20 = jflag(sub.add_parser("analyze", help="re-aggregate a campaign's comparisons by groupings (no GPU)"))
    p20.add_argument("tool", choices=["groups", "hierarchy", "head-to-head", "compare-groupings",
                                      "merge-candidates"])
    p20.add_argument("dir", type=Path, help="campaign folder")
    p20.add_argument("--by", default=None, help="grouping column(s); compare-groupings takes a comma list")
    p20.add_argument("--levels", default=None,
                     help="hierarchy: comma list, top level first, e.g. region,neighborhood")
    p20.add_argument("--within", default=None, help="merge-candidates: only compare groups inside this parent")
    p20.add_argument("--groups-file", type=Path, default=None,
                     help="CSV with parcel_id + group columns (default: the campaign's CAMA snapshot)")
    p20.add_argument("--min-n", type=int, default=1, help="head-to-head: minimum comparisons per pair")
    p20.add_argument("--p-min", type=float, default=0.2,
                     help="merge-candidates: p at or above this = indistinguishable")
    p20.add_argument("--top", type=int, default=15, help="rows shown in the text report")

    p21 = jflag(sub.add_parser("doctor", help="check this machine (GPU, VRAM, 4-bit, disk, cached weights) "
                                              "and recommend a profile; offline"))
    p22 = jflag(sub.add_parser("selftest", help="run the bundled check set: setup correct? ordering preference? "
                                                "(a few minutes on GPU)"))
    p22.add_argument("--profile", default="standard")
    p22.add_argument("--checkset", type=Path, default=None,
                     help="check set folder (default: the one bundled with the program)")
    p22.add_argument("--out", type=Path, default=None, help="results folder (default ~/.hotornot/selftest)")
    p22.add_argument("--record-reference", action="store_true",
                     help="store this run in the check set's manifest as the reference for its profile "
                          "(for whoever maintains the check set)")
    p23 = jflag(sub.add_parser("checkset-build", help="build a check set from picked candidates: neutral "
                                                      "names, metadata stripped, manifest"))
    p23.add_argument("--candidates", type=Path, required=True, help="CSV with group, label, role, photo")
    p23.add_argument("--out", type=Path, required=True)
    p23.add_argument("--version", required=True, help="e.g. checkset.v1")
    p23.add_argument("--ungated", default="", help="groups reported but not required to pass, comma list")

    p24 = jflag(sub.add_parser("fetch-weights", help="download a profile's model weights from Hugging Face "
                                                     "(the only network use; skipped when cached)"))
    p24.add_argument("--profile", default="standard")

    args = ap.parse_args(argv)

    campaign_cmds = ("campaign-new", "campaign-init", "campaign-run", "campaign-import",
                     "campaign-control", "campaign-status", "analyze", "doctor", "selftest",
                     "checkset-build", "fetch-weights", "campaign-scores")
    if args.cmd in campaign_cmds:
        import sys
        as_json = bool(getattr(args, "json", False))
        log = (lambda *a, **k: print(*a, file=sys.stderr, **k)) if as_json else print
        try:
            out = _campaign_cmd(args, log)
        except Exception as e:
            from .analysis import AnalysisError
            from .campaign import CampaignError
            from .runtime import PinMismatch
            known = (CampaignError, AnalysisError, PinMismatch, LookupError, FileNotFoundError)
            if as_json:
                print(json.dumps({"ok": False, "error": str(e), "type": type(e).__name__}))
                return 2
            if isinstance(e, known):
                raise SystemExit(str(e))
            raise
        code = out.pop("_exit", 0) if isinstance(out, dict) else 0
        if as_json:
            print(json.dumps({"ok": code == 0, **out}, indent=2, default=str))
        return code

    if args.cmd == "one":
        _resolve_defaults(args)
        if args.scale:
            judge = _judge(args, args.scale)
            question = judge.scale.text
        elif args.question:
            judge, question = _judge(args), args.question
        else:
            raise SystemExit("give -q QUESTION or --scale NAME")
        row = swap_test(judge, args.a, args.b, question, args.both_neither,
                        args.temperature, args.photo_dir, layout=args.layout,
                        single_question=args.single)
        keys = ["a", "b"] + (["both", "neither"] if args.both_neither else [])
        print(f"\nQ: {question}\n")
        print(f"a = {row['a']}   b = {row['b']}\n")
        print(f"{'':12s}" + "".join(f"{k:>10s}" for k in keys))
        for order, label in (("ab", "a shown 1st"), ("ba", "b shown 1st")):
            print(f"{label:12s}" + "".join(f"{row[f'p_{k}_{order}']:10.3f}" for k in keys))
        print(f"{'debiased':12s}" + "".join(f"{row[f'p_{k}']:10.3f}" for k in keys))
        names = {"first": "A", "second": "B", "both": "C", "neither": "D"}
        for order, label in (("ab", "a shown 1st"), ("ba", "b shown 1st")):
            lg = {k[len("logit_"):-3]: v for k, v in row.items()
                  if k.startswith("logit_") and k.endswith("_" + order)}
            print(f"logits, {label}: " + "  ".join(f"{names[k]}={v:.2f}" for k, v in lg.items()))
        if args.single:
            print(f"single image, \"{args.single}\":  P(yes | a)={row['p_yes_a']:.3f}  "
                  f"P(yes | b)={row['p_yes_b']:.3f}")
        print(f"\nanswer={row['answer']}  swap_gap={row['swap_gap']:.3f}  "
              f"first_bias={row['first_bias']:+.3f}  order_flip={row['order_flip']}  "
              f"({row['seconds']:.1f}s for 2 calls)")
        return 0

    if args.cmd == "make-pairs":
        pairs = build_pairs_from_crosscheck(
            args.crosscheck, args.positive, args.negative, args.question,
            n=args.n, n_controls=args.controls, photo_dir=args.photo_dir,
            require_agreement=not args.include_disagreements,
            min_prob=args.min_prob, seed=args.seed,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(args.out, index=False)
        print(f"wrote {len(pairs)} pairs to {args.out}")
        print(pairs["expected"].value_counts().to_string())
        return 0

    if args.cmd == "run":
        _resolve_defaults(args)
        pairs = pd.read_csv(args.pairs, dtype={"a": str, "b": str})
        if args.kind:
            pairs = pairs[pairs["kind"].isin(args.kind)]
        if args.limit:
            pairs = pairs.head(args.limit)
        if args.scale:
            judge = _judge(args, args.scale)
            pairs = pairs.copy()
            pairs["question"] = judge.scale.text
            sc = judge.scale
            # expected_<family> names the BETTER house on the construct; a
            # reverse-keyed wording (polarity -1) asks for the other one.
            fam_col = f"expected_{sc.base}"
            if fam_col in pairs:
                flip = {"a": "b", "b": "a"} if sc.polarity < 0 else {}
                pairs["expected"] = pairs[fam_col].fillna("").map(lambda e: flip.get(e, e))
            else:
                pairs["expected"] = ""
            if args.out is None:
                args.out = args.pairs.with_name(f"results_{args.pairs.stem}_{sc.prompt_id}.csv")
        else:
            if args.out is None:
                raise SystemExit("--out is required without --scale")
            judge = _judge(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results = run_pairs(judge, pairs, args.out, args.both_neither, args.temperature,
                            args.photo_dir, layout=args.layout)
        if args.scale:
            print(f"\nstore: {judge.misses} model calls, {judge.hits} answered from cache "
                  f"({judge.store.path})")
        _print_summary(results)
        return 0

    if args.cmd == "summarize":
        _print_summary(pd.read_csv(args.results, dtype={"a": str, "b": str}))
        return 0

    if args.cmd == "seed":
        from .seed import describe_seed, load_seed
        from .store import Store
        cfg, _ = _load_cfg(args)
        seed = load_seed(cfg)
        store = Store(args.store or cfg["paths"]["store"])
        snap = store.snapshot_seed(seed, cfg["paths"]["seed_file"], cfg["columns"])
        print(describe_seed(seed))
        print(f"\nseed snapshot {snap} -> {store.path}")
        return 0

    if args.cmd == "report":
        from .report import report
        from .store import Store
        cfg, scales = _load_cfg(args)
        store = Store(args.store or cfg["paths"]["store"])
        names = args.scales_to_report or [n for (n,) in store.conn.execute(
            "SELECT DISTINCT scale FROM comparisons ORDER BY scale")]
        seed = store.seed()
        for n in names:
            if n not in scales:
                print(f"({n}: in the store but not in scales.toml; skipped)\n")
                continue
            print(report(store, scales[n], seed, args.temperature) + "\n")
        return 0

    if args.cmd == "fit":
        from .fit import fit_scale, save_fit, validate
        from .store import Store
        cfg, scales = _load_cfg(args)
        sc = scales[args.scale_name]
        store = Store(args.store or cfg["paths"]["store"])
        from .fit import disagreements, load_for_fit, photo_folio_map, split_half
        sources = args.sources.split(",") if args.sources else None
        res = fit_scale(store, sc, args.method, args.tau, args.temperature, args.pool, scales, sources)
        print(res.summary())
        seed = store.seed()
        sign = 1 if sc.higher_is_better else -1
        if sc.label:
            print("\nvalidation against the seed:")
            print(validate(res, seed, sc.label, sign, args.min_component))
        if args.split_half:
            c, pol = load_for_fit(store, sc, args.pool, scales, sources)
            sh = split_half(c, pol, photo_folio_map(store), args.method, args.tau, args.temperature)
            print(f"\nsplit-half reliability: Spearman {sh['split_half']:+.2f} on {sh['n_images']} images "
                  f"(full length, Spearman-Brown: {sh['spearman_brown']:+.2f}); "
                  f"components per half {sh['components']}")
        if args.disagreements and sc.label:
            photo_dir = Path(cfg["paths"]["photo_dir"])
            show = ["folio_id", "grade", "year_built", "effective_year", "score_pct",
                    "label_pct", "direction"]
            if args.screen:
                from .fit import screen_disagreements
                scr, rec = _screen_judge(args, store, args.screen)
                thr = args.screen_threshold if args.screen_threshold is not None else scr.threshold

                def p_usable(r):
                    path = photo_dir / f"{r['folio_id']}.jpg"
                    return rec.p_yes(path, r["folio_id"]) if path.exists() else 0.0

                ranked = disagreements(res, seed, sc.label, sign, None, args.min_component)
                d = screen_disagreements(ranked, p_usable, args.disagreements, thr)
                d = d.rename(columns={"screen_p": f"{scr.name}_p"})
                show += [f"{scr.name}_p"]
                out = Path(cfg["paths"]["pairs_dir"]) / f"disagreements_{sc.prompt_id}_screened.csv"
            else:
                d = disagreements(res, seed, sc.label, sign, args.disagreements, args.min_component)
                out = Path(cfg["paths"]["pairs_dir"]) / f"disagreements_{sc.prompt_id}.csv"
            d["photo"] = d.folio_id.map(lambda f: str(photo_dir / f"{f}.jpg"))
            d.to_csv(out, index=False)
            with pd.option_context("display.width", 200, "display.max_colwidth", 40):
                if args.screen:
                    clean, flagged = d[~d.flagged], d[d.flagged]
                    print(f"\nscreen {scr.prompt_id} (flag if P(yes) < {thr:g}): "
                          f"{len(d)} photos checked, {len(flagged)} flagged; "
                          f"{rec.misses} model calls, {rec.hits} from the store")
                    print(f"top {len(clean)} clean within-grade disagreements -> {out} "
                          f"(flagged rows included, flagged=True)")
                    print(clean[show].round(2).to_string(index=False))
                    if len(flagged):
                        print("\nflagged (photo likely unusable, review separately):")
                        print(flagged[show].round(2).to_string(index=False))
                else:
                    print(f"\ntop {len(d)} within-grade disagreements -> {out}")
                    print(d[show].round(2).to_string(index=False))
        if args.save:
            print(f"\nsaved as fit {save_fit(store, sc, res)}")
        return 0

    if args.cmd == "design":
        from .design import build_design, describe_design, sample_images
        cfg, _ = _load_cfg(args)
        from .seed import load_seed
        seed = load_seed(cfg)
        imgs = sample_images(seed, args.n, args.min_per_grade, args.seed)
        d = build_design(imgs, args.k, args.r, args.swap_frac, args.seed)
        out = args.out or Path(cfg["paths"]["pairs_dir"]) / f"design_n{args.n}_k{args.k:g}.csv"
        d.to_csv(out, index=False)
        print(describe_design(d, imgs))
        print(f"wrote {out}; ~{len(d) * 2.55 / 60:.0f} min at 2.55 s/call")
        return 0

    if args.cmd == "run-design":
        import time
        if not args.scale:
            raise SystemExit("run-design needs --scale")
        _resolve_defaults(args)
        judge = _judge(args, args.scale, source="design")
        d = pd.read_csv(args.design, dtype={"first": str, "second": str})
        if args.limit:
            d = d.head(args.limit)
        photo_dir = Path(args.photo_dir)
        t0, n = time.time(), len(d)
        print(f"{n} calls for {judge.scale.prompt_id} ({args.layout}); Ctrl-C is safe, re-run resumes")
        for t, r in enumerate(d.itertuples(index=False), 1):
            judge.compare(photo_dir / f"{r.first}.jpg", photo_dir / f"{r.second}.jpg", judge.scale.text,
                          False, args.temperature, r.first, r.second, args.layout, source=r.source)
            if t % 25 == 0 or t == n:
                el = time.time() - t0
                rate = el / max(judge.misses, 1)
                eta = (n - t) * rate if judge.misses else 0
                print(f"  {t}/{n}  new {judge.misses}  cached {judge.hits}  "
                      f"{rate:.2f} s/call  ETA {eta / 60:.0f} min", flush=True)
        print(f"done: {judge.misses} model calls, {judge.hits} from the store")
        return 0

    if args.cmd == "screen":
        from .store import Store
        cfg, _ = _load_cfg(args)
        photo_dir = Path(args.photo_dir or cfg["paths"]["photo_dir"])
        folios = [str(f) for f in args.folios]
        csv_df = None
        if args.csv:
            csv_df = pd.read_csv(args.csv, dtype={args.col: str})
            folios += csv_df[args.col].dropna().tolist()
        if not folios:
            raise SystemExit("give --folios and/or --csv")
        store = Store(args.store or cfg["paths"]["store"])
        scr, rec = _screen_judge(args, store, args.screen_name)
        thr = args.threshold if args.threshold is not None else scr.threshold
        rows = []
        for f in dict.fromkeys(folios):          # keep order, drop duplicates
            path = photo_dir / f"{f}.jpg"
            p = rec.p_yes(path, f) if path.exists() else float("nan")
            rows.append({args.col: f, f"{scr.name}_p": p,
                         "flagged": bool(p < thr) if p == p else True})
        r = pd.DataFrame(rows)
        print(f"{scr.prompt_id}: \"{scr.text}\"  (flag if P(yes) < {thr:g})")
        with pd.option_context("display.float_format", "{:.3f}".format):
            print(r.to_string(index=False))
        print(f"{int(r.flagged.sum())}/{len(r)} flagged; {rec.misses} model calls, "
              f"{rec.hits} from the store")
        out = args.out or (args.csv.with_name(f"{args.csv.stem}_screened.csv") if args.csv else None)
        if out is not None:
            merged = csv_df.merge(r, on=args.col, how="left") if csv_df is not None else r
            merged.to_csv(out, index=False)
            print(f"wrote {out}")
        return 0

    if args.cmd == "copy-prompt":
        from .store import Store
        cfg, scales = _load_cfg(args)
        if args.to_scale not in scales:
            raise SystemExit(f"unknown scale {args.to_scale!r}")
        dst = scales[args.to_scale]
        store = Store(args.store or cfg["paths"]["store"])
        dst_pid = store.register_prompt(dst.name, dst.version, dst.text)
        n = store.copy_prompt_results(args.from_prompt, dst.name, dst_pid)
        print(f"copied {n} model comparisons {args.from_prompt} -> {dst_pid}")
        return 0

    if args.cmd == "sample":
        from .design import describe_stage_a, sample_stage_a
        from .seed import load_seed
        cfg, _ = _load_cfg(args)
        seed = load_seed(cfg)
        bands = tuple(int(x) for x in args.band_counts.split(","))
        s = sample_stage_a(seed, bands, args.distress, args.distress_below,
                           args.raised, args.nbhd_cap, rng_seed=args.seed)
        out = args.out or Path(cfg["paths"]["pairs_dir"]) / "stage_a_sample.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(out, index=False)
        print(describe_stage_a(s))
        print(f"\nwrote {out}")
        missing = int((~s.has_photo).sum())
        if missing:
            print(f"next (VPN): pull photos + dates for the {missing} folios without one:\n"
                  f"  cd ..\\decision_cv_model\n"
                  f"  uv run python pull_front_photos.py --labels \"{Path(out).resolve()}\"")
        return 0

    if args.cmd == "pilot-pairs":
        from .seed import build_pilot_pairs, load_seed
        cfg, scales = _load_cfg(args)
        seed = load_seed(cfg)
        pairs = build_pilot_pairs(seed, scales, cfg.get("pilot", {}))
        out = args.out or Path(cfg["paths"]["pairs_dir"]) / "pilot_pairs.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(out, index=False)
        print(f"wrote {len(pairs)} pairs to {out}")
        print(pairs["kind"].value_counts().to_string())
        print(f"~{2 * len(pairs)} model calls per scale at about 2.4 s each "
              f"(~{2 * len(pairs) * 2.4 / 60:.0f} min)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
