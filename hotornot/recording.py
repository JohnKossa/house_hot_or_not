"""A judge wrapper that records every call in the store and answers repeats
from it.

Because the VLM judge is deterministic, a call with the same model, prompt,
layout, resolution, menu and photos in the same order always returns the same
logits. RecordingJudge looks the call up first and only runs the model on a
miss, so re-running a probe, re-summarizing at another temperature, or
re-fitting with a different stratification never costs GPU time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .decision import PairDecision
from .store import Store

_LOGIT_COLS = {"first": "logit_a", "second": "logit_b", "both": "logit_c", "neither": "logit_d"}


class RecordingJudge:
    def __init__(self, store: Store, scale, run_id: int, judge_id: str,
                 judge=None, judge_factory=None, max_pixels: Optional[int] = None,
                 source: str = "probe", photo_dates: Optional[dict] = None):
        """`judge` (a PairJudge) or `judge_factory` (callable returning one). With
        a factory the model is only loaded on the first cache miss."""
        self.store, self.scale, self.run_id = store, scale, run_id
        self.judge_id, self.max_pixels, self.source = judge_id, max_pixels, source
        self._judge, self._factory = judge, judge_factory
        self.photo_dates = photo_dates or {}
        self.prompt_id = store.register_prompt(scale.name, scale.version, scale.text)
        self.hits = self.misses = 0

    @property
    def judge(self):
        if self._judge is None:
            self._judge = self._factory()
        return self._judge

    def compare(self, first, second, question, both_neither=False, temperature=1.0,
                first_id=None, second_id=None, layout="question-first", priority=None,
                source=None):
        if question != self.scale.text:
            raise ValueError("RecordingJudge only asks its scale's registered question.")
        first_id = str(first_id or Path(first).stem)
        second_id = str(second_id or Path(second).stem)
        ph1 = self.store.register_photo(first, first_id, self.photo_dates.get(first_id))
        ph2 = self.store.register_photo(second, second_id, self.photo_dates.get(second_id))
        menu = "ABCD" if both_neither else "AB"

        row = self.store.find_model_call(self.scale.name, self.prompt_id, self.judge_id, layout,
                                         self.max_pixels, menu, ph1, ph2)
        if row is not None:
            self.hits += 1
            logits = {k: row[c] for k, c in _LOGIT_COLS.items() if row[c] is not None}
            if (row["folio_first"], row["folio_second"]) != (first_id, second_id):
                # Same pixels attached to different folios (shared building photo):
                # reuse the answer, but record it under these folios too.
                self.store.add_model_comparison(
                    run_id=self.run_id, scale=self.scale.name, prompt_id=self.prompt_id,
                    folio_first=first_id, folio_second=second_id, photo_first=ph1,
                    photo_second=ph2, judge_id=self.judge_id, layout=layout,
                    max_pixels=self.max_pixels, menu=menu, logits=logits, seconds=0.0,
                    source="photo_dup", priority=priority)
            return PairDecision.from_logits(question, first_id, second_id, logits, temperature,
                                            seconds=0.0, cached=True)

        self.misses += 1
        d = self.judge.compare(first, second, question, both_neither, temperature,
                               first_id, second_id, layout)
        self.store.add_model_comparison(
            run_id=self.run_id, scale=self.scale.name, prompt_id=self.prompt_id,
            folio_first=first_id, folio_second=second_id, photo_first=ph1, photo_second=ph2,
            judge_id=self.judge_id, layout=layout, max_pixels=self.max_pixels, menu=menu,
            logits=d.logits, seconds=d.seconds, source=source or self.source, priority=priority)
        return d

    def p_yes(self, image, question, temperature=1.0):
        return self.judge.p_yes(image, question, temperature)
