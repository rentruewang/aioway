# Copyright (c) AIoWay Authors - All Rights Reserved

"Tiny random checkpoints from the Hub, real inputs: every head runs and its real outputs match its signature."

import pytest
import transformers as T

from aioway.ops import GEN_HEADS, HEAD_RULES, HfFwdOp, HfGenOp, ValueOp

pytestmark = pytest.mark.hub

_SMALL_FAILS: dict[type, str] = {}
"Heads whose tiny checkpoint fails, and why."


def test_small_forward(request: pytest.FixtureRequest, head, inputs, only_cuda):
    if head.auto not in HEAD_RULES:
        pytest.skip("no signature")

    if reason := _SMALL_FAILS.get(head.auto):
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    model = head.auto.from_pretrained(head.repo).to(only_cuda).eval()
    op = HfFwdOp(
        ValueOp(T.BatchFeature(inputs(head.autos, model.config))),
        model=model,
        head=head.auto,
    )
    out = op()

    # Real mode: `check` runs `check_data` on the values too.
    op.__domain__.check(out)


def test_small_generate(head, inputs, only_cuda):
    if not issubclass(head.auto, GEN_HEADS):
        pytest.skip("no `generate`")

    model = head.auto.from_pretrained(head.repo).to(only_cuda).eval()

    # `generate` makes the decoder inputs.
    ins = inputs(head.autos, model.config)
    ins = {k: v for k, v in ins.items() if not k.startswith("decoder_")}
    settings = {"max_new_tokens": 2, "pad_token_id": 0, "decoder_start_token_id": 0}
    op = HfGenOp(
        ValueOp(T.BatchFeature(ins)), model=model, head=head.auto, settings=settings
    )
    out = op()

    op.__domain__.check(out)
