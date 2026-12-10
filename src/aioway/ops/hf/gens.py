# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfGenOp`: HF `generate` on a dict of kwargs."

import dataclasses as dcls
import typing
from collections import abc as cabc

import torch
import transformers as T

from aioway.ops.domains import Domain, dict_domain, tokens_domain
from aioway.ops.ops import OpDomainMismatch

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

    settings: dict[str, typing.Any] = dcls.field(default_factory=dict, kw_only=True)
    "`GenerationConfig` fields, e.g. `max_new_tokens`, `num_beams`, `do_sample`."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        # `generate` makes the decoder inputs.
        ins = self.sig.input
        keep = lambda d: {k: v for k, v in d.items() if not k.startswith("decoder_")}
        return [dict_domain(keep(ins.fields), optional=keep(ins.optional))]

    @typing.override
    def _infer_domain(self) -> Domain:
        if not issubclass(self.head, GEN_HEADS):
            raise OpDomainMismatch(f"{self.head.__name__} has no standard `generate`")

        config: typing.Any = self.model.config
        return tokens_domain(config.get_text_config().vocab_size)

    @typing.override
    def execute(self) -> torch.Tensor:
        generate: typing.Any = self.model.generate
        return generate(**self.x(), **self.settings)
