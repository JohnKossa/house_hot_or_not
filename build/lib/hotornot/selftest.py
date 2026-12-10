"""`selftest`: is this install set up right, and does its model have an ordering
preference? Runs a small bundled check set in both orders, a few minutes on GPU.

A check set is a folder: neutral photo names + manifest.json. Each group is a
two-label trait (e.g. one vs two stories) with a question whose right answer
is one label. Pairs:
  known-answer  one photo of each label: the model should pick the right one
                in BOTH orders
  control       two photos of the same label: no right answer, so the share
                of picks going to the first slot is pure position bias

Pass rules per gated group (the probe's existing rules, SPEC findings 3-5):
  accuracy      known-answer pairs right in both orders    >= 0.90
  order flips   answer changes when the order is swapped   <= 0.10
  swap gap      mean |P(a | a first) - P(a | a second)|    <  0.10
  first bias    mean first-slot preference on controls     |x| <= 0.15
                -- ranking (scale) groups only. On a trait question a control
                pair has no right answer, so its controls measure how that
                untuned wording breaks ties (first run, 2026-12-10: stories
                controls all leaned to Image B, -0.50, with accuracy 1.00 and no
                flips), not a configuration fault. Trait groups report it as info.
Ranking groups use every same-label pair as a control, for a stable estimate.
A group can be ungated (reported, not required) while its photos are provisional.

Results stay on this machine (default ~/.hotornot/selftest/); nothing is sent.
"""

from __future__ import annotations

import itertools
import json
import shutil
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from .probe import swap_test

RULES = {"accuracy_min": 0.90, "order_flip_max": 0.10, "swap_gap_max": 0.10, "first_bias_abs_max": 0.15}
DEFAULT_OUT = Path.home() / ".hotornot" / "selftest"

# trait groups the builder knows: label pairs, the question, which label is the answer
GROUPS = {
    "stories": {"labels": ["1 story", "2 stories"], "positive": "2 stories",
                "question": "Which house has two stories?"},
    "roof": {"labels": ["shingle (asphalt/composition)", "metal"], "positive": "metal",
             "question": "Which house has a metal roof?"},
    "condition": {"labels": ["run-down", "well kept"], "better": "well kept", "scale": "condition"},
}


# -- building a check set ---------------------------------------------------------

def build_checkset(candidates_csv: Path, out_dir: Path, version: str,
                   ungated: tuple = (), quality: int = 92) -> dict:
    """Copy the picked photos with neutral names, re-encoded WITHOUT metadata
    (no EXIF: capture date, GPS), and write manifest.json. Parcel ids are not
    kept anywhere in the output."""
    from PIL import Image
    c = pd.read_csv(candidates_csv, dtype={"folio_id": str})
    picks = c[c.role == "pick"].reset_index(drop=True)
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    photos = []
    for k, r in enumerate(picks.itertuples(), 1):
        if r.group not in GROUPS or r.label not in GROUPS[r.group]["labels"]:
            raise ValueError(f"unknown group/label {r.group!r}/{r.label!r} in {candidates_csv}")
        name = f"check_{k:02d}.jpg"
        with Image.open(r.photo) as im:
            clean = Image.new("RGB", im.size)
            clean.paste(im.convert("RGB"))          # pixels only: drops EXIF, ICC, XMP
            clean.save(out_dir / name, "JPEG", quality=quality)
        photos.append({"file": name, "group": r.group, "label": r.label})
    groups = {g: {**spec, "gated": g not in ungated} for g, spec in GROUPS.items()
              if any(p["group"] == g for p in photos)}
    manifest = {"checkset": version, "created": time.strftime("%Y-%m-%d"), "rules": RULES,
                "groups": groups, "photos": photos, "reference": {}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


BUNDLED = Path(__file__).resolve().parent / "checkset"


def default_checkset() -> Optional[Path]:
    """The check set shipped inside the package, if this install has one."""
    return BUNDLED if (BUNDLED / "manifest.json").exists() else None


def load_checkset(path: Path) -> dict:
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    m["dir"] = str(path)
    return m


# -- pairs ---------------------------------------------------------------------------

def plan_pairs(m: dict, scales: Optional[dict] = None, controls_per_label: int = 2) -> list[dict]:
    """Every known-answer pair (label A x label B) plus up to `controls_per_label`
    same-label pairs per label. The question for a scale group is the scale's
    registered text; its answer follows the scale's polarity."""
    rows = []
    for g, spec in m["groups"].items():
        if "scale" in spec:
            if scales is None:
                from .config import load_scales
                scales = load_scales()
            sc = scales[spec["scale"]]
            question = sc.text
            other = [x for x in spec["labels"] if x != spec["better"]][0]
            positive = spec["better"] if sc.polarity > 0 else other
            qid = sc.prompt_id
        else:
            question, positive, qid = spec["question"], spec["positive"], f"trait:{g}"
        by = {lab: [p["file"] for p in m["photos"] if p["group"] == g and p["label"] == lab]
              for lab in spec["labels"]}
        neg = [x for x in spec["labels"] if x != positive][0]
        for a, b in itertools.product(by[positive], by[neg]):
            rows.append({"group": g, "kind": "known", "a": a, "b": b, "expected": "a",
                         "question": question, "question_id": qid})
        n_ctrl = None if "scale" in spec else controls_per_label      # ranking group: all of them
        for lab, files in by.items():
            for a, b in list(itertools.combinations(files, 2))[:n_ctrl]:
                rows.append({"group": g, "kind": "control", "a": a, "b": b, "expected": "",
                             "question": question, "question_id": qid})
    return rows


# -- run ---------------------------------------------------------------------------------

def evaluate(results: pd.DataFrame, m: dict) -> dict:
    rules = {**RULES, **m.get("rules", {})}
    groups = {}
    for g, spec in m["groups"].items():
        r = results[results.group == g]
        k, c = r[r.kind == "known"], r[r.kind == "control"]
        both = (k.correct_ab.astype(bool) & k.correct_ba.astype(bool)) if len(k) else pd.Series(dtype=bool)
        mx = {"known_pairs": int(len(k)), "control_pairs": int(len(c)),
              "accuracy_both_orders": float(both.mean()) if len(k) else None,
              "order_flip_rate": float(k.order_flip.astype(bool).mean()) if len(k) else None,
              "mean_swap_gap": float(k.swap_gap.mean()) if len(k) else None,
              "control_first_bias": float(c.first_bias.mean()) if len(c) else None}
        fails = []
        if mx["accuracy_both_orders"] is not None and mx["accuracy_both_orders"] < rules["accuracy_min"]:
            fails.append(f"accuracy {mx['accuracy_both_orders']:.2f} < {rules['accuracy_min']}")
        if mx["order_flip_rate"] is not None and mx["order_flip_rate"] > rules["order_flip_max"]:
            fails.append(f"order flips {mx['order_flip_rate']:.2f} > {rules['order_flip_max']}")
        if mx["mean_swap_gap"] is not None and mx["mean_swap_gap"] >= rules["swap_gap_max"]:
            fails.append(f"swap gap {mx['mean_swap_gap']:.3f} >= {rules['swap_gap_max']}")
        notes = []
        bias_bad = (mx["control_first_bias"] is not None
                    and abs(mx["control_first_bias"]) > rules["first_bias_abs_max"])
        if bias_bad and "scale" in spec:
            fails.append(f"first-slot bias {mx['control_first_bias']:+.2f} beyond +/-{rules['first_bias_abs_max']}")
        elif bias_bad:
            notes.append(f"tie-breaking leans to one slot on this trait question "
                         f"({mx['control_first_bias']:+.2f}); informational, not a ranking-prompt bias")
        groups[g] = {**mx, "kind": "ranking" if "scale" in spec else "trait",
                     "gated": bool(spec.get("gated", True)), "passed": not fails, "failures": fails,
                     "notes": notes}

    gated = {g: v for g, v in groups.items() if v["gated"]}
    passed = bool(gated) and all(v["passed"] for v in gated.values())
    acc_fail = [g for g, v in gated.items() if any(f.startswith("accuracy") for f in v["failures"])]
    bias_fail = [g for g, v in gated.items() if any(not f.startswith("accuracy") for f in v["failures"])]
    if passed:
        verdict = "PASS: the model reads the photos correctly and shows no ordering preference"
    elif acc_fail and len(acc_fail) == len(gated):
        verdict = ("FAIL (setup): wrong answers on every known-answer group. Likely a setup problem: "
                   "wrong or corrupted model weights, a different profile than intended, or images not loading. "
                   "Run doctor, then re-download the profile's weights.")
    elif bias_fail and not acc_fail:
        verdict = ("FAIL (ordering preference): answers are right but depend on which photo is shown first, "
                   "so rankings from this profile would carry a position bias.")
    else:
        verdict = f"FAIL: {', '.join(f'{g}: {'; '.join(v['failures'])}' for g, v in gated.items() if v['failures'])}"
    return {"passed": passed, "verdict": verdict, "groups": groups, "rules": rules}


def _advice(out: dict) -> str:
    if out["passed"]:
        return ""
    if out["profile"] != "standard":
        return f" Try the validated standard profile (selftest --profile standard)."
    return (" On the standard profile this is unexpected: compare with the reference run in the "
            "check set's manifest, run doctor, and re-download the weights if they differ.")


def run_selftest(checkset: Path, profile: str = "standard", judge=None, out_dir: Optional[Path] = None,
                 layout: str = "question-first", log=print) -> dict:
    """`judge`: anything with PairJudge.compare(...); default loads the profile's model."""
    from .campaign import PROFILES
    m = load_checkset(checkset)
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; one of {', '.join(PROFILES)}")
    prof = PROFILES[profile]
    pairs = plan_pairs(m)
    log(f"selftest {m['checkset']}: {len(m['photos'])} photos, {len(pairs)} pairs x 2 orders "
        f"on profile {profile} ({prof['model']}, {'4-bit' if prof['load_in_4bit'] else 'fp16'})")
    t0 = time.time()
    if judge is None:
        from .pair_judge import PairJudge
        log("loading the model (first run downloads its weights) ...")
        judge = PairJudge(max_pixels=prof["max_pixels"], model_id=prof["model"], load_in_4bit=prof["load_in_4bit"])
    d = Path(m["dir"])
    rows = []
    for k, p in enumerate(pairs, 1):
        row = swap_test(judge, d / p["a"], d / p["b"], p["question"], False, 1.0, d,
                        expected=p["expected"], layout=layout)
        rows.append({**p, **{kk: v for kk, v in row.items() if kk not in ("question",)}})
        if k % 10 == 0 or k == len(pairs):
            log(f"  {k}/{len(pairs)} pairs")
    res = pd.DataFrame(rows)
    ev = evaluate(res, m)
    out = {"checkset": m["checkset"], "profile": profile, "model": prof["model"],
           "load_in_4bit": prof["load_in_4bit"], "max_pixels": prof["max_pixels"], "layout": layout,
           "seconds": round(time.time() - t0, 1), "when": time.strftime("%Y-%m-%d %H:%M:%S"), **ev}
    out["verdict"] += _advice(out)
    ref = m.get("reference", {}).get(profile)
    if ref:
        out["reference"] = ref
    out_dir = Path(out_dir) if out_dir else DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"selftest_{m['checkset']}_{profile}_{time.strftime('%Y%m%d_%H%M%S')}"
    (out_dir / f"{stem}.json").write_text(json.dumps(out, indent=2))
    res.to_csv(out_dir / f"{stem}_pairs.csv", index=False)
    out["outputs"] = [str(out_dir / f"{stem}.json"), str(out_dir / f"{stem}_pairs.csv")]
    log(report(out))
    return out


def record_reference(checkset: Path, out: dict) -> dict:
    """Store a run's verdict and metrics in the manifest as the reference for its profile."""
    path = Path(checkset) / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    keep = ("accuracy_both_orders", "order_flip_rate", "mean_swap_gap", "control_first_bias", "passed")
    m.setdefault("reference", {})[out["profile"]] = {
        "when": out["when"], "model": out["model"], "load_in_4bit": out["load_in_4bit"],
        "max_pixels": out["max_pixels"], "passed": out["passed"], "verdict": out["verdict"],
        "groups": {g: {k: v[k] for k in keep} for g, v in out["groups"].items()}}
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m["reference"][out["profile"]]


def report(out: dict) -> str:
    lines = [out["verdict"], ""]
    for g, v in out["groups"].items():
        f = lambda x, fmt: "-" if x is None else format(x, fmt)
        lines.append(f"  {g:10s} {v.get('kind', ''):7s} {'gated' if v['gated'] else 'info ':5s} "
                     f"{'pass' if v['passed'] else 'FAIL'}  "
                     f"accuracy {f(v['accuracy_both_orders'], '.2f')}  flips {f(v['order_flip_rate'], '.2f')}  "
                     f"swap gap {f(v['mean_swap_gap'], '.3f')}  first bias {f(v['control_first_bias'], '+.2f')}  "
                     f"({v['known_pairs']} known, {v['control_pairs']} control pairs)")
        for x in v["failures"]:
            lines.append(f"      - {x}")
        for x in v.get("notes", []):
            lines.append(f"      (note) {x}")
    if out.get("reference"):
        lines.append(f"\n  reference run ({out['profile']}): {out['reference'].get('verdict', '')}")
    lines.append(f"\n  {out['seconds']} s; results in {out.get('outputs', ['(not saved)'])[0]}")
    return "\n".join(lines)
