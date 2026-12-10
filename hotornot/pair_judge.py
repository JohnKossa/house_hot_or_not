"""Two-image comparisons on top of decision_cv_model's DecisionScorer.

Both photos go into ONE prompt as separate images, each introduced by a text
label ("Image A:" <img>, "Image B:" <img>). As in decision_cv_model, we do a
single forward pass and softmax the logits of single-token answer labels
(A / B, optionally C = both, D = neither) at the answer position.

The model and processor are borrowed from a DecisionScorer, so one loaded model
can serve both single-image and pair questions.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image

from decision_cv_model import DecisionScorer

from .decision import PairDecision

ImageInput = Union[str, Path, Image.Image]

# Qwen2.5-VL spends one visual token per 28x28 pixel patch. Capping each image at
# 1280 patches keeps two images comfortably inside the 3060's VRAM and roughly
# fixes cost per call regardless of how large the source photo is.
DEFAULT_MAX_PIXELS = 1280 * 28 * 28

# (scored token, menu text, canonical result key)
_MENU_TWO = [("A", "Image A", "first"), ("B", "Image B", "second")]
_MENU_FOUR = _MENU_TWO + [("C", "Both images", "both"), ("D", "Neither image", "neither")]


def load_image(image: ImageInput, max_pixels: Optional[int] = DEFAULT_MAX_PIXELS) -> Image.Image:
    """Open as RGB and downscale (aspect preserved) to at most `max_pixels`."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    if max_pixels:
        w, h = image.size
        if w * h > max_pixels:
            s = math.sqrt(max_pixels / (w * h))
            image = image.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
    return image


class PairJudge:
    """Ask a question about two images at once and score the answer labels."""

    def __init__(
        self,
        scorer: Optional[DecisionScorer] = None,
        max_pixels: Optional[int] = DEFAULT_MAX_PIXELS,
        **scorer_kwargs,
    ):
        self.scorer = scorer if scorer is not None else DecisionScorer(**scorer_kwargs)
        self.model = self.scorer.model
        self.processor = self.scorer.processor
        self.max_pixels = max_pixels
        self._token_ids = {tok: self.scorer._single_token_id(tok) for tok, _, _ in _MENU_FOUR}

    # -- prompt ---------------------------------------------------------------

    @staticmethod
    def menu_text(both_neither: bool = False) -> str:
        menu = _MENU_FOUR if both_neither else _MENU_TWO
        return "\n".join(f"{tok}. {text}" for tok, text, _ in menu)

    @classmethod
    def build_prompt(cls, question: str, both_neither: bool = False) -> str:
        return (
            "You are shown two photos of houses, labeled Image A and Image B.\n\n"
            f"{question}\n\n{cls.menu_text(both_neither)}\n\n"
            "Answer with the single letter of the best option."
        )

    def build_content(self, img_a, img_b, question: str, both_neither: bool, layout: str) -> list:
        """Message content for the two prompt layouts.

        images-first:   "Image A:" <a> "Image B:" <b> question + menu
        question-first: question, "Image A:" <a> "Image B:" <b>, menu
                        (the model sees the images already knowing what to look for)
        """
        if layout == "images-first":
            return [
                {"type": "text", "text": "Image A:"},
                {"type": "image", "image": img_a},
                {"type": "text", "text": "Image B:"},
                {"type": "image", "image": img_b},
                {"type": "text", "text": self.build_prompt(question, both_neither)},
            ]
        if layout == "question-first":
            return [
                {"type": "text", "text": (
                    "You will be shown two photos of houses, labeled Image A and Image B, "
                    f"and asked one question about them.\n\nQuestion: {question}\n\nImage A:")},
                {"type": "image", "image": img_a},
                {"type": "text", "text": "Image B:"},
                {"type": "image", "image": img_b},
                {"type": "text", "text": (
                    f"Question: {question}\n\n{self.menu_text(both_neither)}\n\n"
                    "Answer with the single letter of the best option.")},
            ]
        raise ValueError(f"unknown layout {layout!r}")

    # -- pair -----------------------------------------------------------------

    def compare(
        self,
        first: ImageInput,
        second: ImageInput,
        question: str,
        both_neither: bool = False,
        temperature: float = 1.0,
        first_id: Optional[str] = None,
        second_id: Optional[str] = None,
        layout: str = "images-first",
    ) -> PairDecision:
        """One ordered comparison: `first` is shown as Image A, `second` as B."""
        t0 = time.perf_counter()
        img_a = load_image(first, self.max_pixels)
        img_b = load_image(second, self.max_pixels)
        messages = [
            {"role": "user", "content": self.build_content(img_a, img_b, question, both_neither, layout)}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Image order here must match the order of image entries in `messages`.
        inputs = self.processor(
            text=[text], images=[img_a, img_b], padding=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model(**inputs)
        last = out.logits[0, -1, :].float()

        menu = _MENU_FOUR if both_neither else _MENU_TWO
        label_logits = torch.stack([last[self._token_ids[tok]] for tok, _, _ in menu])
        probs = torch.softmax(label_logits / temperature, dim=-1)

        return PairDecision(
            question=question,
            first_id=str(first_id if first_id is not None else _name(first)),
            second_id=str(second_id if second_id is not None else _name(second)),
            probabilities={key: probs[i].item() for i, (_, _, key) in enumerate(menu)},
            logits={key: label_logits[i].item() for i, (_, _, key) in enumerate(menu)},
            temperature=temperature,
            seconds=time.perf_counter() - t0,
        )

    # -- single image (for cross-checking pair answers) -----------------------

    def p_yes(self, image: ImageInput, question: str, temperature: float = 1.0) -> float:
        """P(Yes) for a yes/no question about ONE image, same resizing as pairs."""
        d = self.scorer.score(
            load_image(image, self.max_pixels), question, ["Yes", "No"], temperature=temperature
        )
        return d.probabilities["Yes"]


def _name(image: ImageInput) -> str:
    if isinstance(image, Image.Image):
        return "<PIL image>"
    return Path(image).stem
