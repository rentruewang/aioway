# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfGenOp`: HF `generate` on a dict of kwargs."

import typing

import torch
import transformers as T
from torch import nn

from aioway._signs import TSpecSign
from aioway.ops.ops import OpTSpecMismatch
from aioway.ops.thunks import Thunk, thunk
from aioway.t import dict_tspec, tokens_tspec

from .ops import HfFwdOp, hf_sign
from .rules import HEAD_RULES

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

    @property
    @typing.override
    def __tspec_sign__(self) -> TSpecSign:
        if not issubclass(self.head, GEN_HEADS):
            raise OpTSpecMismatch(f"{self.head.__name__} has no standard `generate`")

        if self.head not in HEAD_RULES:
            return NotImplemented

        # `generate` makes the decoder inputs.
        keep = lambda d: {k: v for k, v in d.items() if not k.startswith("decoder_")}
        ins = self.sig.input
        config: typing.Any = self.model.config
        vocab = config.get_text_config().vocab_size
        return hf_sign(
            dict_tspec(keep(ins.fields), optional=keep(ins.optional)),
            tokens_tspec(vocab),
        )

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
) -> Thunk[torch.Tensor]:
    "The `head`'s `generate` on `x`, as a `Thunk`."
    return thunk(HfGenOp(model, head, settings), x)
