"""Torch-free result type, shared by the live judge and the store cache."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# canonical result keys, in menu order (A, B, C, D)
KEYS = ["first", "second", "both", "neither"]


@dataclass
class PairDecision:
    """Result of one ordered comparison (first image shown as Image A)."""

    question: str
    first_id: str
    second_id: str
    # canonical key -> probability. Keys: first, second[, both, neither]
    probabilities: dict[str, float]
    logits: dict[str, float] = field(default_factory=dict)
    temperature: float = 1.0
    seconds: float = 0.0
    cached: bool = False

    @property
    def best(self) -> str:
        return max(self.probabilities, key=self.probabilities.get)

    @property
    def p_first(self) -> float:
        return self.probabilities["first"]

    @property
    def p_second(self) -> float:
        return self.probabilities["second"]

    @classmethod
    def from_logits(cls, question, first_id, second_id, logits: dict, temperature=1.0,
                    seconds=0.0, cached=False) -> "PairDecision":
        keys = [k for k in KEYS if logits.get(k) is not None]
        m = max(logits[k] for k in keys)
        ex = {k: math.exp((logits[k] - m) / temperature) for k in keys}
        z = sum(ex.values())
        return cls(question, first_id, second_id, {k: ex[k] / z for k in keys},
                   {k: logits[k] for k in keys}, temperature, seconds, cached)
