"""Single-image yes/no screens: photo-usability checks, recorded in the store.

A screen asks one yes/no question about ONE photo (e.g. "is the house clearly
visible?") and gates which photos are trusted downstream -- it is not a ranking
scale. Same determinism rule as pair calls: identical model + prompt +
resolution + pixels always return the same logits, so every answer is stored
once (keyed on the photo's content hash) and repeats are free.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from .clock import awake_seconds
from .store import Store


class RecordingScreen:
    def __init__(self, store: Store, screen, run_id: int, judge_id: str,
                 judge=None, judge_factory=None, max_pixels: Optional[int] = None):
        """`judge` (a PairJudge, whose single-image scorer is used) or
        `judge_factory` (callable returning one). With a factory the model is
        only loaded on the first cache miss."""
        self.store, self.screen, self.run_id = store, screen, run_id
        self.judge_id, self.max_pixels = judge_id, max_pixels
        self._judge, self._factory = judge, judge_factory
        self.prompt_id = store.register_prompt(screen.name, screen.version, screen.text)
        self.hits = self.misses = 0

    @property
    def judge(self):
        if self._judge is None:
            self._judge = self._factory()
        return self._judge

    def logits(self, image, folio_id=None) -> tuple[float, float]:
        """(logit_yes, logit_no) for this photo, from the store when already asked."""
        folio_id = str(folio_id or Path(image).stem)
        ph = self.store.register_photo(image, folio_id)
        row = self.store.find_screen(self.prompt_id, self.judge_id, self.max_pixels, ph)
        if row is not None:
            self.hits += 1
            return row["logit_yes"], row["logit_no"]
        self.misses += 1
        from .pair_judge import load_image  # lazy: pulls in torch
        scorer = getattr(self.judge, "scorer", self.judge)
        t0 = awake_seconds()
        d = scorer.score(load_image(image, self.max_pixels), self.screen.text, ["Yes", "No"])
        ly, ln = d.logits["Yes"], d.logits["No"]
        self.store.add_screen(run_id=self.run_id, prompt_id=self.prompt_id, folio_id=folio_id,
                              photo_sha256=ph, judge_id=self.judge_id, max_pixels=self.max_pixels,
                              logit_yes=ly, logit_no=ln, seconds=awake_seconds() - t0)
        return ly, ln

    def p_yes(self, image, folio_id=None, temperature: float = 1.0) -> float:
        ly, ln = self.logits(image, folio_id)
        return 1.0 / (1.0 + math.exp(-(ly - ln) / temperature))
