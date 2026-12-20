# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfGenOp`: HF `generate` on a dict of kwargs."

import typing

import torch
import transformers as T
from torch import nn

from .autos import Autos
from .ops import HfFwdOp

__all__ = ["GEN_HEADS", "HfGenOp"]


GEN_HEADS = (
    T.AutoModelForCausalLM,
    T.AutoModelForSeq2SeqLM,
    T.AutoModelForSpeechSeq2Seq,
    T.AutoModelForImageTextToText,
    T.AutoModelForMultimodalLM,
)
"Heads with standard `generate` (token in, token out). Overrides (RNNT, TDT, TTS) not yet."


class HfGenOp(HfFwdOp):
    """
    An HF head's `generate` on `x`, a dict of `forward` kwargs, -> `sequences` (tokens).
    Decoder-only: includes the prompt; encoder-decoder: decoder tokens only.
    """

    def __init__(
        self,
        model: nn.Module,
        autos: Autos,
        settings: dict[str, typing.Any] | None = None,
    ) -> None:
        super().__init__(model, autos)
        self.settings = {} if settings is None else settings
        "`GenerationConfig` fields, e.g. `max_new_tokens`, `num_beams`, `do_sample`."

    def forward(self, x) -> torch.Tensor:
        generate: typing.Any = self.model.generate
        return generate(**x, **self.settings)
