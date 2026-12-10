"""Decision scorer: turn a vision-language model into a classifier by reading the
logits of single-token answer labels in one forward pass.

Copied from the decision_cv_model project (decision_cv_model/scorer.py, commit
27c2ea0) so this program has no dependency on that checkout. Behavior is
unchanged: stored judgments stay valid cache hits only while the forward pass
is identical, so change this file deliberately (and expect to bump the judge id).

Core decision scorer.

Loads a Qwen2.5-VL model (4-bit by default) and scores a menu of options for a
given image + question by reading the logits of single-token labels at the
answer position. No autoregressive generation is performed: one forward pass per
question.

Two modes:
  * single-choice (default): options are mutually exclusive. The label logits
    (A, B, C, ...) are softmaxed into one distribution that sums to 1.
  * multi-label: each option is scored independently as a Yes/No question and we
    report P(Yes) per option (sigmoid-style), so they need not sum to 1.
"""

from __future__ import annotations

import string
import sys
from dataclasses import dataclass, field
from typing import Union

import torch
from PIL import Image

# Candidate single-character labels used for single-choice questions.
_LABELS = list(string.ascii_uppercase)

ImageInput = Union[str, Image.Image]


@dataclass
class Decision:
    """Result of scoring a menu of options."""

    question: str
    options: list[str]
    # option text -> probability
    probabilities: dict[str, float]
    mode: str
    temperature: float
    # raw logits per option, for debugging / calibration work
    logits: dict[str, float] = field(default_factory=dict)

    @property
    def best(self) -> str:
        """Option with the highest probability."""
        return max(self.probabilities, key=self.probabilities.get)

    def to_json(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "best": self.best,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


class DecisionScorer:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ):
        # Imported lazily so that `import hotornot.scorer` is cheap and does not
        # require transformers/accelerate to be present until a model is loaded.
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        self.model_id = model_id

        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        # transformers>=5 kernelizes by default, which pulls Hub kernels
        # (e.g. liger-kernels) that import `triton`. triton has no Windows
        # wheel, so kernelization hard-fails there. These kernels are a
        # Linux/CUDA speed optimization only -- disabling falls back to the
        # standard torch path with identical results.
        kernel_kwargs = {"use_kernels": False} if sys.platform == "win32" else {}

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quant_config,
            torch_dtype=torch.float16,
            device_map=device_map,
            **kernel_kwargs,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer

    # -- public API ---------------------------------------------------------

    def score(
        self,
        image: ImageInput,
        question: str,
        options: list[str],
        multi_label: bool = False,
        temperature: float = 1.0,
    ) -> Decision:
        """Score `options` for `question` about `image`.

        single-choice: softmax over the option label logits (A/B/C/...).
        multi-label:   P(Yes) for each option, scored independently.
        """
        if multi_label:
            return self._score_multi_label(image, question, options, temperature)
        return self._score_single_choice(image, question, options, temperature)

    # -- single choice ------------------------------------------------------

    def _score_single_choice(
        self,
        image: ImageInput,
        question: str,
        options: list[str],
        temperature: float,
    ) -> Decision:
        if len(options) > len(_LABELS):
            raise ValueError(f"At most {len(_LABELS)} options supported, got {len(options)}")

        labels = _LABELS[: len(options)]
        menu = "\n".join(f"{lab}. {opt}" for lab, opt in zip(labels, options))
        prompt = (
            f"{question}\n\n{menu}\n\n"
            "Answer with the single letter of the best option."
        )

        last_logits = self._forward_last_logits(image, prompt)
        label_ids = [self._single_token_id(lab) for lab in labels]
        label_logits = last_logits[label_ids]  # (n_options,)

        probs = torch.softmax(label_logits / temperature, dim=-1)

        return Decision(
            question=question,
            options=options,
            probabilities={opt: probs[i].item() for i, opt in enumerate(options)},
            mode="single_choice",
            temperature=temperature,
            logits={opt: label_logits[i].item() for i, opt in enumerate(options)},
        )

    # -- multi label --------------------------------------------------------

    def _score_multi_label(
        self,
        image: ImageInput,
        question: str,
        options: list[str],
        temperature: float,
    ) -> Decision:
        yes_id = self._single_token_id("Yes")
        no_id = self._single_token_id("No")

        probabilities: dict[str, float] = {}
        logits_out: dict[str, float] = {}
        for opt in options:
            prompt = (
                f"{question}\n\n"
                f"Consider this option: {opt}\n"
                "Does it apply to the image? Answer Yes or No."
            )
            last_logits = self._forward_last_logits(image, prompt)
            pair = torch.stack([last_logits[yes_id], last_logits[no_id]])
            p_yes = torch.softmax(pair / temperature, dim=-1)[0]
            probabilities[opt] = p_yes.item()
            logits_out[opt] = last_logits[yes_id].item()

        return Decision(
            question=question,
            options=options,
            probabilities=probabilities,
            mode="multi_label",
            temperature=temperature,
            logits=logits_out,
        )

    # -- internals ----------------------------------------------------------

    def _forward_last_logits(self, image: ImageInput, prompt: str) -> torch.Tensor:
        """Run one forward pass and return the logits at the answer position."""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model(**inputs)

        # logits for the next token after the prompt = first token of the answer
        return out.logits[0, -1, :].float()

    def _single_token_id(self, label: str) -> int:
        """Token id for a label that we expect to encode to a single token.

        We score the first token the model would emit for the answer. If a label
        does not encode to exactly one token we warn and use its first token,
        which keeps A/B/C/D-style labels exact while degrading gracefully.
        """
        ids = self.tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            import warnings

            warnings.warn(
                f"Label {label!r} encodes to {len(ids)} tokens {ids}; "
                "using the first. Prefer single-token labels (A/B/C/D, Yes/No)."
            )
        return ids[0]
