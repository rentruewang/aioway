# Copyright (c) AIoWay Authors - All Rights Reserved

"Tiny random checkpoints from the Hub, real inputs: every head runs and its real outputs match its signature."

import itertools

import pytest
import torch
import transformers as T
from torch import nn

from aioway.ops import (
    GEN_HEADS,
    HEAD_RULES,
    HfFwdOp,
    hf_fwd_thunk,
    hf_gen_thunk,
    value_thunk,
)
from aioway.t import tokens_tspec

_NO_TINY = {T.AutoModelForDecision}
"Heads without a tiny checkpoint on the Hub (Jev)."

_SMALL_FAILS = {
    T.AutoModelForPointmapEstimation: "tiny config: 4 pointmap channels, docs (and the rule) say 3",
}
"Heads whose tiny checkpoint fails, and why."


def _weights_on_device(model: nn.Module, device: torch.device) -> bool:
    "Every parameter and buffer is on `device` (type only, `cuda` matches `cuda:0`)."
    return all(
        t.device.type == device.type
        for t in itertools.chain(model.parameters(), model.buffers())
    )


def test_small_forward(request: pytest.FixtureRequest, head, inputs, only_cuda):
    if head.auto not in HEAD_RULES:
        pytest.skip("no signature")

    if head.auto in _NO_TINY:
        pytest.skip("no tiny checkpoint")

    if reason := _SMALL_FAILS.get(head.auto):
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    model = head.auto.from_pretrained(head.repo).eval()
    assert _weights_on_device(model, only_cuda)
    thunk = hf_fwd_thunk(
        value_thunk(T.BatchFeature(inputs(head.autos, model.config))),
        model=model,
        head=head.auto,
    )
    out = thunk()

    # Real mode: `assert_is_in` checks the values too.
    assert isinstance(thunk.op, HfFwdOp)
    thunk.op.sig.output.assert_is_in(out)


def test_small_generate(head, inputs, only_cuda):
    if not issubclass(head.auto, GEN_HEADS):
        pytest.skip("no `generate`")

    model = head.auto.from_pretrained(head.repo).eval()
    assert _weights_on_device(model, only_cuda)

    # `generate` makes the decoder inputs.
    ins = inputs(head.autos, model.config)
    ins = {k: v for k, v in ins.items() if not k.startswith("decoder_")}
    settings = {"max_new_tokens": 2, "pad_token_id": 0, "decoder_start_token_id": 0}
    thunk = hf_gen_thunk(
        value_thunk(T.BatchFeature(ins)),
        model=model,
        head=head.auto,
        settings=settings,
    )
    out = thunk()

    tokens_tspec(model.config.get_text_config().vocab_size).assert_is_in(out)
