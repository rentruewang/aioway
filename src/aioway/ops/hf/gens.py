# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfGenThunk`: HF `generate` on a dict of kwargs."

import dataclasses as dcls
import typing

import torch
import transformers as T

from .ops import HfFwdThunk

__all__ = ["GEN_HEADS", "HfGenThunk"]


GEN_HEADS = (
    T.AutoModelForCausalLM,
    T.AutoModelForSeq2SeqLM,
    T.AutoModelForSpeechSeq2Seq,
    T.AutoModelForImageTextToText,
    T.AutoModelForMultimodalLM,
)
"Heads with standard `generate` (token in, token out). Overrides (RNNT, TDT, TTS) not yet."


class HfGenThunk(HfFwdThunk):
    """
    An HF head's `generate` on `x`, a dict of `forward` kwargs, -> `sequences` (tokens).
    Decoder-only: includes the prompt; encoder-decoder: decoder tokens only.
    """

    settings: dict[str, typing.Any] = dcls.field(default_factory=dict, kw_only=True)
    "`GenerationConfig` fields, e.g. `max_new_tokens`, `num_beams`, `do_sample`."

    @typing.override
    def execute(self) -> torch.Tensor:
        generate: typing.Any = self.model.generate
        return generate(**self.x(), **self.settings)
