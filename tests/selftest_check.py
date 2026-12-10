"""Checks for hotornot.selftest and hotornot.doctor. Run: python tests/selftest_check.py (no GPU)

1. checkset-build: neutral names, EXIF/GPS stripped, no parcel ids in the output
2. a good judge passes; verdict and per-group metrics
3. a first-slot-biased judge (right answers, order-dependent): fails as an
   ordering preference, not as a setup problem
4. a judge that ignores the photos: fails as a setup problem
5. ungated groups are reported but don't decide the verdict
6. doctor returns checks, profiles and a recommendation (or says why not)
"""

import json
import math
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hotornot.decision import PairDecision  # noqa: E402
from hotornot.selftest import build_checkset, load_checkset, plan_pairs, run_selftest  # noqa: E402


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        ok.failed += 1


ok.failed = 0
quiet = lambda *a, **k: None

LABELS = [("stories", "1 story", 3), ("stories", "2 stories", 3), ("roof", "metal", 3),
          ("roof", "shingle (asphalt/composition)", 3), ("condition", "well kept", 4), ("condition", "run-down", 4)]


def make_candidates(tmp: Path) -> Path:
    src = tmp / "src"
    src.mkdir()
    rows, k = [], 0
    for g, lab, n in LABELS:
        for _ in range(n):
            fid = f"1000{k:04d}"
            im = Image.new("RGB", (40, 30), (k * 9 % 255, k * 23 % 255, k * 41 % 255))
            ex = Image.Exif()
            ex[0x0132] = "2024:05:01 10:00:00"                     # DateTime
            ex[0x8825] = {1: "N", 2: (26.0, 33.0, 0.0), 3: "W", 4: (81.0, 52.0, 0.0)}  # GPS IFD
            im.save(src / f"{fid}.jpg", exif=ex)
            rows.append({"group": g, "label": lab, "role": "pick", "folio_id": fid,
                         "photo": str(src / f"{fid}.jpg")})
            k += 1
    rows.append({"group": "roof", "label": "metal", "role": "alternate", "folio_id": "19999999",
                 "photo": str(src / "10000000.jpg")})
    p = tmp / "cands.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


class SimJudge:
    """Logit gap = skill x (first is the answer - second is) + first-slot bias + noise.
    Knows the truth from the manifest; `skill=0` ignores the photos entirely."""

    def __init__(self, m, skill=4.0, bias=0.0, noise=0.3, seed=0):
        self.label = {p["file"]: p["label"] for p in m["photos"]}
        self.answer = {}
        for p in plan_pairs(m):
            if p["kind"] == "known":
                self.answer[p["question"]] = self.label[p["a"]]
        self.skill, self.bias, self.noise = skill, bias, noise
        self.rng = random.Random(seed)

    def compare(self, first, second, question, both_neither=False, temperature=1.0,
                first_id=None, second_id=None, layout="question-first"):
        ans = self.answer[question]
        x = lambda f: 1.0 if self.label[Path(f).name] == ans else 0.0
        d = self.skill * (x(first) - x(second)) + self.bias + self.rng.gauss(0, self.noise)
        return PairDecision.from_logits(question, first_id, second_id, {"first": d / 2, "second": -d / 2})


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        print("1. checkset-build")
        cands = make_candidates(tmp)
        with Image.open(pd.read_csv(cands).photo[0]) as im:
            ok(len(im.getexif()) > 0, "source photos carry EXIF (date + GPS)")
        cs = tmp / "cs"
        m = build_checkset(cands, cs, "checkset.test", ungated=("condition",))
        files = sorted(p.name for p in cs.iterdir())
        ok(files == sorted([f"check_{k:02d}.jpg" for k in range(1, 21)] + ["manifest.json"]),
           "20 picks -> check_01..20.jpg + manifest (alternates left out)")
        no_exif = all(len(Image.open(cs / f).getexif()) == 0 and "exif" not in Image.open(cs / f).info
                      for f in files if f.endswith(".jpg"))
        ok(no_exif, "no EXIF / GPS / capture date in the shipped photos")
        text = (cs / "manifest.json").read_text()
        ok("1000" not in text and "src" not in text, "no parcel ids or source paths in the manifest")
        ok(not m["groups"]["condition"]["gated"] and m["groups"]["roof"]["gated"], "condition ungated as asked")
        m = load_checkset(cs)
        pairs = plan_pairs(m)
        known = sum(p["kind"] == "known" for p in pairs)
        ctrl = len(pairs) - known
        ok(known == 9 + 9 + 16 and ctrl == 4 + 4 + 12,
           f"{len(pairs)} pairs: {known} known-answer + {ctrl} controls (ranking group: all 12 same-label pairs)")
        cond = [p for p in pairs if p["group"] == "condition" and p["kind"] == "known"]
        ok(all(m_lab == "run-down" for m_lab in
               [{q["file"]: q["label"] for q in m["photos"]}[p["a"]] for p in cond]),
           "condition answer follows the scale's polarity (reverse-keyed: run-down)")

        print("2. good judge")
        out = run_selftest(cs, judge=SimJudge(m), out_dir=tmp / "res", log=quiet)
        g = out["groups"]
        ok(out["passed"] and out["verdict"].startswith("PASS"), out["verdict"][:60])
        ok(g["stories"]["accuracy_both_orders"] == 1.0 and abs(g["roof"]["control_first_bias"]) < 0.15,
           "accuracy 1.0, no first-slot bias")
        ok(all(Path(p).exists() for p in out["outputs"]), "results JSON + per-pair CSV written locally")

        print("3. first-slot-biased judge")
        out = run_selftest(cs, judge=SimJudge(m, bias=2.5), out_dir=tmp / "res", log=quiet)
        ok(not out["passed"] and "ordering preference" in out["verdict"], out["verdict"][:70])
        ok(all(v["accuracy_both_orders"] == 1.0 for v in out["groups"].values()),
           "answers are still right in both orders (so it's not a setup failure)")
        ok(out["groups"]["stories"]["control_first_bias"] > 0.5, "controls expose the bias")

        print("4. judge that ignores the photos")
        out = run_selftest(cs, judge=SimJudge(m, skill=0.0, noise=3.0), out_dir=tmp / "res", log=quiet)
        ok(not out["passed"] and "FAIL (setup)" in out["verdict"], out["verdict"][:60])

        print("5. ungated groups")
        class Mixed(SimJudge):          # good on traits, biased on the condition prompt only
            def compare(self, first, second, question, *a, **k):
                self.bias = 2.5 if "run-down" in question else 0.0
                return super().compare(first, second, question, *a, **k)
        out = run_selftest(cs, judge=Mixed(m), out_dir=tmp / "res", log=quiet)
        ok(out["passed"] and not out["groups"]["condition"]["passed"],
           "condition fails but is ungated: overall PASS, failure still reported")

        print("5b. tie-breaking on a trait question (what the first GPU run showed)")
        class TieBreak(SimJudge):       # clean on known pairs; on a no-answer trait pair, leans to Image B
            def compare(self, first, second, question, *a, **k):
                same = self.label[Path(first).name] == self.label[Path(second).name]
                self.bias = -3.0 if same and "two stories" in question else 0.0
                return super().compare(first, second, question, *a, **k)
        m2 = load_checkset(cs)
        m2["groups"]["condition"]["gated"] = True          # gate the ranking group for this check
        (cs / "manifest.json").write_text(json.dumps({k: v for k, v in m2.items() if k != "dir"}, indent=2))
        out = run_selftest(cs, judge=TieBreak(m2), out_dir=tmp / "res", log=quiet)
        st = out["groups"]["stories"]
        ok(out["passed"] and st["passed"] and st["control_first_bias"] < -0.4 and st["notes"],
           f"trait tie-breaking ({st['control_first_bias']:+.2f}) is a note, not a failure")
        out = run_selftest(cs, judge=Mixed(m2), out_dir=tmp / "res", log=quiet)
        ok(not out["passed"] and "ordering preference" in out["verdict"]
           and "first-slot bias" in " ".join(out["groups"]["condition"]["failures"]),
           "bias on the RANKING prompt fails the gated ranking group")
        ok("unexpected" in out["verdict"], "standard-profile failure doesn't tell you to try the standard profile")

        print("6. doctor")
        from hotornot.doctor import diagnose
        d = diagnose()
        ok({"checks", "profiles", "recommendation", "gpu", "ok"} <= set(d) and len(d["profiles"]) == 5,
           f"doctor: {len(d['checks'])} checks, 5 profiles, recommendation "
           f"{d['recommendation']['profile'] if d['recommendation'] else None}")
        json.dumps(d)
        ok(True, "doctor output is JSON-serializable")

    print("\nall checks passed" if not ok.failed else f"\n{ok.failed} check(s) FAILED")
    return 1 if ok.failed else 0


if __name__ == "__main__":
    sys.exit(main())
