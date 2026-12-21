# Copyright (c) AIoWay Authors - All Rights Reserved

"Fake models (no weights), fake inputs: every head builds, runs and matches its signature."

import pathlib

import pytest
import torch
import transformers as T
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway.ops import (
    HEAD_RULES,
    Autos,
    HfFwdOp,
    hf_fake_mode,
    hf_fwd_thunk,
    hf_gen_thunk,
    value_thunk,
)
from aioway.t import all_fake, tokens_tspec
from aioway.t.faten import RouteFatenMode


def test_all_heads(heads):
    names = (n for n in dir(T) if n.startswith("AutoModelFor"))
    assert {h.auto for h in heads} == {getattr(T, n) for n in names}


def test_fake_init(request: pytest.FixtureRequest, tmp_path: pathlib.Path, head):
    if head.fail:
        request.applymarker(pytest.mark.xfail(reason=head.fail, strict=True))

    CONFIG_MAPPING[head.model_type]().save_pretrained(tmp_path)
    model, tokenizer = head.autos.from_pretrained(str(tmp_path))

    assert head.auto._model_mapping[type(model.config)] is type(model)
    assert all_fake(list(model.parameters()))
    assert tokenizer is None


def test_tokenizer(tmp_path: pathlib.Path):
    T.BertConfig(vocab_size=8).save_pretrained(tmp_path)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hi", "a", "b"])
    )
    T.BertTokenizer(str(vocab)).save_pretrained(tmp_path)

    autos = Autos(T.AutoModelForSequenceClassification, T.AutoTokenizer)
    _, tokenizer = autos.from_pretrained(str(tmp_path))
    assert tokenizer("hi")["input_ids"] == [2, 5, 3]


# forward ====

_FORWARD_FAILS = {
    # VITS: int `.item()` is both the frame count (`max(sum(durations))`) and a channel
    # count (`num_channels_tensor[0]`), no single placeholder fits. Real tiny VITS passes.
    T.AutoModelForTextToWaveform: "BUG in fake mode: int `.item()` is frames and channels",
    # Grid / split sizes come from `image_grid_thw` values, placeholders in fake mode.
    T.AutoModelForImageTextToText: "BUG in fake mode: M-RoPE sizes from `image_grid_thw` values",
    T.AutoModelForMultimodalLM: "BUG in fake mode: M-RoPE sizes from `image_grid_thw` values",
}


def test_fake_forward(request: pytest.FixtureRequest, head, inputs):
    if head.auto not in HEAD_RULES:
        pytest.skip("no signature")

    if reason := head.fail or _FORWARD_FAILS.get(head.auto):
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    with head.init():
        model = head.auto.from_config(CONFIG_MAPPING[head.model_type]()).eval()

    with head.forward():
        ins = inputs(head.autos, model.config)
        thunk = hf_fwd_thunk(
            value_thunk(T.BatchFeature(ins)), model=model, head=head.auto
        )
        out = thunk()

    # Fake outputs: value checks need `RouteFatenMode`.
    with RouteFatenMode().activate():
        assert isinstance(thunk.op, HfFwdOp)
        thunk.op.sig.output.assert_is_in(out)


def test_fake_forward_detr(timm, inputs):
    # Same head, a different output layout than `head`'s model (mask2former).
    auto = T.AutoModelForUniversalSegmentation

    with hf_fake_mode():
        model = auto.from_config(CONFIG_MAPPING["detr"]()).eval()
        ins = inputs(Autos(auto, T.AutoImageProcessor), model.config)
        thunk = hf_fwd_thunk(value_thunk(T.BatchFeature(ins)), model=model, head=auto)
        out = thunk()

    # Fake outputs: value checks need `RouteFatenMode`.
    with RouteFatenMode().activate():
        assert isinstance(thunk.op, HfFwdOp)
        thunk.op.sig.output.assert_is_in(out)


@pytest.mark.parametrize(
    "pixels, ok",
    [
        (torch.rand(2, 3, 8, 8), True),  # LLaVA `[B, C, H, W]`.
        (torch.rand(16, 12), True),  # Qwen-VL flattened patches `[N, C * p * p]`.
        (torch.randint(0, 9, (16, 12)), False),  # Not float.
    ],
)
def test_vlm_pixels(pixels: torch.Tensor, ok: bool):
    config = CONFIG_MAPPING["llava"]()
    pixel_values = HEAD_RULES[T.AutoModelForImageTextToText](config).input.fields[
        "pixel_values"
    ]
    assert (pixels in pixel_values) == ok


# generate ====


def test_fake_generate(gen, inputs):
    with gen.init():
        model = gen.auto.from_config(
            CONFIG_MAPPING[gen.model_type](**gen.config)
        ).eval()

    with gen.forward():
        # `generate` makes the decoder inputs.
        ins = inputs(gen.autos, model.config)
        ins = {k: v for k, v in ins.items() if not k.startswith("decoder_")}
        settings = {"max_new_tokens": 2, "pad_token_id": 0, "decoder_start_token_id": 0}
        thunk = hf_gen_thunk(
            value_thunk(T.BatchFeature(ins)),
            model=model,
            head=gen.auto,
            settings=settings,
        )
        out = thunk()

    # Fake outputs: value checks need `RouteFatenMode`.
    vocab = model.config.get_text_config().vocab_size
    with RouteFatenMode().activate():
        tokens_tspec(vocab).assert_is_in(out)
