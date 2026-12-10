"""Checks for the photo-usability screen plumbing: config parsing, the store's
screens table and dedupe cache, RecordingScreen caching, and the screened
disagreement walk. Run: python tests/screen_check.py   (no GPU needed; torch is
imported once for image loading but never runs a model).
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hotornot.config import load_screens  # noqa: E402
from hotornot.fit import screen_disagreements  # noqa: E402
from hotornot.screen import RecordingScreen  # noqa: E402
from hotornot.store import Store  # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    status = "ok" if cond else "FAIL"
    print(f"[{status:4s}] {name}")
    PASS += bool(cond)
    assert cond, name


class FakeScorer:
    """Stands in for DecisionScorer.score; p_yes per folio via the image name."""

    def __init__(self, logits_by_name):
        self.logits_by_name = logits_by_name
        self.calls = 0

    def score(self, image, question, options):
        self.calls += 1
        ly, ln = self.logits_by_name[getattr(image, "_name", None)]

        class D:
            logits = {"Yes": ly, "No": ln}

        return D()


def main():
    screens = load_screens()
    check("scales.toml has the 'visible' screen", "visible" in screens)
    scr = screens["visible"]
    check("visible.v1 prompt_id", scr.prompt_id == "visible.v1")
    check("threshold parsed", scr.threshold == 0.8)  # calibrated 2026-12-07, SPEC finding 12

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        store = Store(tmp / "t.sqlite")
        pid = store.register_prompt(scr.name, scr.version, scr.text)
        run = store.start_run("screen", {})

        # two photo files with distinct content
        from PIL import Image
        for name, color in (("F001", (200, 50, 50)), ("F002", (50, 200, 50))):
            Image.new("RGB", (64, 64), color).save(tmp / f"{name}.jpg")

        ph1 = store.register_photo(tmp / "F001.jpg", "F001")
        store.add_screen(run_id=run, prompt_id=pid, folio_id="F001", photo_sha256=ph1,
                         judge_id="fake@4bit", max_pixels=None, logit_yes=2.0, logit_no=0.0)
        dup = store.add_screen(run_id=run, prompt_id=pid, folio_id="F001", photo_sha256=ph1,
                               judge_id="fake@4bit", max_pixels=None, logit_yes=2.0, logit_no=0.0)
        check("exact repeat is ignored (unique index)", dup is None)
        row = store.find_screen(pid, "fake@4bit", None, ph1)
        check("find_screen hits on the photo hash", row is not None and row["logit_yes"] == 2.0)
        df = store.screens(pid)
        check("screens() derives p_yes from logits", abs(df.p_yes.iloc[0] - 0.8808) < 1e-3)

        # RecordingScreen: first call misses (fake model), second is a cache hit
        import hotornot.pair_judge as pj
        orig = pj.load_image

        def tagged_load(image, max_pixels=None):
            img = orig(image, max_pixels)
            img._name = Path(image).stem
            return img

        pj.load_image = tagged_load
        try:
            scorer = FakeScorer({"F002": (-1.0, 1.0)})
            rec = RecordingScreen(store, scr, run, "fake@4bit", judge=scorer, max_pixels=None)
            p1 = rec.p_yes(tmp / "F002.jpg", "F002")
            p2 = rec.p_yes(tmp / "F002.jpg", "F002")
            check("p_yes from logits", abs(p1 - 0.1192) < 1e-3)
            check("second call answered from the store", scorer.calls == 1 and rec.hits == 1)
            check("identical answers", p1 == p2)
        finally:
            pj.load_image = orig
            store.close()

    # screened walk: flagged rows don't count toward n, list extends past them
    ranked = pd.DataFrame({"folio_id": [f"F{i}" for i in range(6)],
                           "gap": [-0.9, 0.8, -0.7, 0.6, -0.5, 0.4]})
    p_by_folio = {"F0": 0.1, "F1": 0.9, "F2": 0.2, "F3": 0.8, "F4": 0.7, "F5": 0.9}
    out = screen_disagreements(ranked, lambda r: p_by_folio[r["folio_id"]], n=3, threshold=0.5)
    check("walk stops after n clean (screened 5 of 6)", len(out) == 5)
    check("flagged rows kept and marked", out.flagged.tolist() == [True, False, True, False, False])
    check("clean rows are the next most confident", out[~out.flagged].folio_id.tolist() == ["F1", "F3", "F4"])
    check("walk returns screen_p", abs(out.screen_p.iloc[0] - 0.1) < 1e-9)

    print(f"\n{PASS} checks passed")


if __name__ == "__main__":
    main()
