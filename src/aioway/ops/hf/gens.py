# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfGenOp`: HF `generate` on a dict of kwargs."

import typing

import torch
import transformers as T
from torch import nn

from aioway.ops.ops import OpThunk, Thunk

from .ops import HfFwdOp

__all__ = ["GEN_HEADS", "HfGenOp", "hf_gen_thunk"]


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

    `settings` are `GenerationConfig` fields, e.g. `max_new_tokens`, `num_beams`, `do_sample`.
    """

    def __init__(
        self,
        model: nn.Module,
        head: type,
        settings: dict[str, typing.Any] | None = None,
    ) -> None:
        super().__init__(model, head)
        self.settings = dict(settings or {})

    @typing.override
    def forward(self, x) -> torch.Tensor:
        generate: typing.Any = self.model.generate
        return generate(**x, **self.settings)


# Utilities ====


def hf_gen_thunk(
    x: Thunk,
    *,
    model: nn.Module,
    head: type,
    settings: dict[str, typing.Any] | None = None,
) -> OpThunk[torch.Tensor]:
    "The `head`'s `generate` on `x`, as a `Thunk`."
    return HfGenOp(model, head, settings).thunk(x)
