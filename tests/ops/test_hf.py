# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib
import typing
from importlib import util

import pytest
import torch
import transformers as T
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway._utils import reg_rule_list
from aioway.ops import (
    HEAD_RULES,
    Autos,
    HfFwdOp,
    ValueOp,
    from_fake_pretrained,
    hf_fake_mode,
    hf_faten_rules,
)
from aioway.t import all_fake, fake_mode, route_faten_mode


@pytest.fixture
def timm():
    return pytest.importorskip("timm")


def _head(
    auto: type,
    model_type: str,
    mode=fake_mode,
    fail: str | None = None,
    needs: str = "",
):
    "A head, a model type it maps to, the fake mode to build in, why it fails if it does, a package it needs."

    marks = [pytest.mark.xfail(reason=fail, strict=True)] if fail else []

    if needs and util.find_spec(needs) is None:
        marks.append(pytest.mark.skip(reason=f"needs `{needs}`"))

    return pytest.param(
        auto,
        model_type,
        mode,
        id=auto.__name__.removeprefix("AutoModelFor"),
        marks=marks,
    )


def _heads():
    "Every `AutoModelFor*` head."

    # Plain fake mode.
    yield _head(T.AutoModelForAudioClassification, "audio-spectrogram-transformer")
    yield _head(T.AutoModelForAudioFrameClassification, "data2vec-audio")
    yield _head(T.AutoModelForAudioXVector, "data2vec-audio")
    yield _head(T.AutoModelForCTC, "data2vec-audio")
    yield _head(T.AutoModelForCausalLM, "gpt2")
    yield _head(T.AutoModelForDecision, "jev")
    yield _head(T.AutoModelForDepthEstimation, "dpt")
    yield _head(T.AutoModelForDocumentQuestionAnswering, "layoutlm")
    yield _head(T.AutoModelForImageTextToText, "cosmos3_edge")
    yield _head(T.AutoModelForKeypointDetection, "superpoint")
    yield _head(T.AutoModelForKeypointMatching, "efficientloftr")
    yield _head(T.AutoModelForMaskGeneration, "sam")
    yield _head(T.AutoModelForMaskedImageModeling, "swin")
    yield _head(T.AutoModelForMaskedLM, "bert")
    yield _head(T.AutoModelForMultimodalLM, "cosmos3_edge")
    yield _head(T.AutoModelForMultipleChoice, "bert")
    yield _head(T.AutoModelForNextSentencePrediction, "bert")
    yield _head(T.AutoModelForObjectDetection, "yolos")
    yield _head(T.AutoModelForPreTraining, "bert")
    yield _head(T.AutoModelForQuestionAnswering, "bert")
    yield _head(T.AutoModelForRNNT, "nemotron3_5_asr")
    yield _head(T.AutoModelForSemanticSegmentation, "dpt")
    yield _head(T.AutoModelForSeq2SeqLM, "t5")
    yield _head(T.AutoModelForSequenceClassification, "bert")
    yield _head(T.AutoModelForSpeechSeq2Seq, "whisper")
    yield _head(T.AutoModelForTDT, "parakeet_tdt")
    yield _head(T.AutoModelForTableQuestionAnswering, "tapas")
    yield _head(T.AutoModelForTextEncoding, "bert")
    yield _head(T.AutoModelForTextRecognition, "pp_ocrv5_mobile_rec")
    yield _head(T.AutoModelForTextToSpectrogram, "fastspeech2_conformer")
    yield _head(T.AutoModelForTextToWaveform, "bark")
    yield _head(T.AutoModelForTimeSeriesPrediction, "timesfm")
    yield _head(T.AutoModelForTokenClassification, "bert")
    yield _head(T.AutoModelForUniversalSegmentation, "mask2former")
    yield _head(T.AutoModelForVideoClassification, "videomae")
    yield _head(T.AutoModelForVisualQuestionAnswering, "vilt")
    yield _head(T.AutoModelForZeroShotImageClassification, "clip")
    yield _head(T.AutoModelForZeroShotObjectDetection, "owlvit")

    # Init loops on a bool `.item()` (e.g. `trunc_normal_` resampling): alternate it.
    alt = hf_fake_mode
    yield _head(T.AutoModelForAudioTokenization, "dac", mode=alt)
    yield _head(T.AutoModelForImageClassification, "vit", mode=alt)
    yield _head(T.AutoModelForImageToImage, "swin2sr", mode=alt)
    yield _head(T.AutoModelForInstanceSegmentation, "rf_detr", mode=alt)
    yield _head(T.AutoModelForNormalEstimation, "tipsv2_dpt", mode=alt)
    yield _head(T.AutoModelForPoseEstimation, "vitpose", mode=alt)

    # Optional dependency `timm`: skipped if not installed.
    yield _head(T.AutoModelForImageSegmentation, "detr", needs="timm")

    # BUG inside HF: default config doesn't build, also in real mode.
    bug = "BUG inside HF: default config doesn't build, also in real mode"
    yield _head(T.AutoModelForImageMatting, "vitmatte", fail=bug)
    yield _head(T.AutoModelForPointmapEstimation, "sapiens2", fail=bug)

    # BUG in fake mode: `.to()` in init swaps params, fake params have weakrefs.
    bug = "BUG in fake mode: can't swap `Linear.weight`"
    yield _head(T.AutoModelForTableRecognition, "slanext", fail=bug)


class _NoTokenizer:
    "Skips the tokenizer, only the model is tested."

    @classmethod
    def from_pretrained(cls, name: str) -> None:
        return None


def test_all_heads():
    names = (n for n in dir(T) if n.startswith("AutoModelFor"))
    assert {p.values[0] for p in _heads()} == {getattr(T, n) for n in names}


@pytest.mark.parametrize("auto, model_type, mode", _heads())
def test_fake_init(tmp_path: pathlib.Path, auto: type, model_type: str, mode):
    CONFIG_MAPPING[model_type]().save_pretrained(tmp_path)
    model, tokenizer = from_fake_pretrained(
        str(tmp_path), Autos(auto, _NoTokenizer, mode)
    )

    assert auto._model_mapping[type(model.config)] is type(model)
    assert all_fake(list(model.parameters()))
    assert tokenizer is None


def test_tokenizer(tmp_path: pathlib.Path):
    T.BertConfig(vocab_size=8).save_pretrained(tmp_path)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hi", "a", "b"])
    )
    T.BertTokenizer(str(vocab)).save_pretrained(tmp_path)

    _, tokenizer = from_fake_pretrained(
        str(tmp_path),
        Autos(T.AutoModelForSequenceClassification, T.AutoTokenizer),
    )
    assert tokenizer("hi")["input_ids"] == [2, 5, 3]


# forward (mock: fake model, fake inputs) ====

B, L = 2, 8


def _cfg(config, name: str, default):
    "`config.name`, else from a sub config (`vision_config`...), else `default`."

    if (value := getattr(config, name, None)) is not None:
        return value

    for sub in vars(config).values():
        if isinstance(sub, T.PretrainedConfig) and (value := getattr(sub, name, None)):
            return value

    return default


def _image(config, *lead: int):
    size = _cfg(config, "image_size", 224)
    h, w = (size, size) if isinstance(size, int) else tuple(size)[-2:]
    return torch.rand(*lead, _cfg(config, "num_channels", 3), h, w)


def _ids(config, *shape: int):
    return torch.randint(0, config.get_text_config().vocab_size, shape)


def _inputs(auto: type, config) -> dict:
    "Fake `forward` kwargs, the required keys of `HEAD_RULES[auto]`'s input."

    special = {
        T.AutoModelForMultipleChoice: lambda: {"input_ids": _ids(config, B, 2, L)},
        T.AutoModelForVideoClassification: lambda: {
            "pixel_values": _image(config, B, _cfg(config, "num_frames", 16))
        },
        T.AutoModelForKeypointMatching: lambda: {"pixel_values": _image(config, B, 2)},
        T.AutoModelForAudioTokenization: lambda: {
            "input_values": torch.rand(B, 1, 16_000)
        },
        T.AutoModelForSpeechSeq2Seq: lambda: {
            "input_features": torch.rand(B, config.num_mel_bins, 3000),
            "decoder_input_ids": _ids(config, B, 4),
        },
        T.AutoModelForTableQuestionAnswering: lambda: {
            "input_ids": _ids(config, B, L),
            "token_type_ids": torch.zeros(B, L, 7, dtype=torch.long),
        },
        T.AutoModelForDocumentQuestionAnswering: lambda: {
            "input_ids": _ids(config, B, L),
            "bbox": torch.zeros(B, L, 4, dtype=torch.long),
        },
        # AST (the test model): a spectrogram `[frames, bins]`, not a wave.
        T.AutoModelForAudioClassification: lambda: {
            "input_values": torch.rand(B, config.max_length, config.num_mel_bins)
        },
        # PP-OCR default config pools height / 24 with a 3-row kernel: height >= 72.
        T.AutoModelForTextRecognition: lambda: {
            "pixel_values": torch.rand(B, 3, 72, 320)
        },
        # RF-DETR windows: patch grid (size / 14) divisible by `num_windows` (4).
        T.AutoModelForInstanceSegmentation: lambda: {
            "pixel_values": torch.rand(B, 3, 560, 560)
        },
        # Jev: a batch of one prompt; 2 questions at token 3 (2 options) and 6 (3 options).
        T.AutoModelForDecision: lambda: {
            "input_ids": _ids(config, 1, L),
            "marks": torch.tensor([[3, 6]]),
            "num_options": torch.tensor([[2, 3]]),
            "question_type_ids": torch.tensor([[0, 2]]),
        },
        # Qwen-VL-style VLM: flattened patches + `image_grid_thw` + image tokens.
        T.AutoModelForImageTextToText: lambda: _vlm_inputs(config),
        T.AutoModelForMultimodalLM: lambda: _vlm_inputs(config),
    }

    if auto in special:
        return special[auto]()

    # Common signature.
    sig = HEAD_RULES[auto](config)
    common = {
        "input_ids": lambda: _ids(config, B, L),
        "decoder_input_ids": lambda: _ids(config, B, 4),
        "pixel_values": lambda: _image(config, B),
        "input_values": lambda: torch.rand(B, 16_000),
        "input_features": lambda: torch.rand(B, 100, _cfg(config, "num_mel_bins", 80)),
        "past_values": lambda: torch.rand(B, 64),
    }
    return {k: common[k]() for k in sig.input.fields}


def _vlm_inputs(config) -> dict:
    "Cosmos3Edge / Qwen-VL: one image per row, grid `(t, h, w)` patches, merged `merge ** 2` per token."

    vc = config.vision_config
    t, h, w = 1, 16, 20
    n = t * h * w // vc.spatial_merge_size**2
    row = [config.vision_start_token_id] + [config.image_token_id] * n
    ids = torch.tensor([row + [config.vision_end_token_id]] * B)
    return {
        "input_ids": ids,
        "mm_token_type_ids": (ids == config.image_token_id).long(),
        "pixel_values": torch.rand(B * t * h * w, 3 * vc.patch_size**2),
        "image_grid_thw": torch.tensor([[t, h, w]] * B),
    }


def _int_item_rules(n: int):
    "`hf_faten_rules`, but an int `.item()` is `n` (e.g. a length that must match a tensor's)."

    def is_int_item(thunk) -> bool:
        if thunk.func is not torch.ops.aten._local_scalar_dense.default:
            return False
        (x,) = thunk.args
        return not (
            x.dtype.is_floating_point or x.dtype.is_complex or x.dtype == torch.bool
        )

    rules: typing.Any = reg_rule_list()
    rules.register_adhoc(is_int_item)(lambda _: n)
    for rule in hf_faten_rules():
        rules.append(rule)
    return rules


_FORWARD_MODES: dict[type, typing.Callable[[], typing.ContextManager]] = {
    # FastSpeech2 length regulator: `max(sum(durations)).item()` sizes the frames
    # `repeat_interleave` makes (1 per token, `L`), so `.item()` must be `L`.
    T.AutoModelForTextToSpectrogram: lambda: route_faten_mode(_int_item_rules(L)),
}
"Per head fake mode for the forward, default `hf_fake_mode`."

_FORWARD_MODELS = {
    # Bark has no `forward` (only `generate`); VITS is the plain text -> waveform model.
    T.AutoModelForTextToWaveform: "vits",
}
"Per head model for the forward, default the init test's."

_FORWARD_FAILS = {
    # VITS: int `.item()` is both the frame count (`max(sum(durations))`) and a channel
    # count (`num_channels_tensor[0]`), no single placeholder fits. Real tiny VITS passes.
    T.AutoModelForTextToWaveform: "BUG in fake mode: int `.item()` is frames and channels",
    # Grid / split sizes come from `image_grid_thw` values, placeholders in fake mode.
    T.AutoModelForImageTextToText: "BUG in fake mode: M-RoPE sizes from `image_grid_thw` values",
    T.AutoModelForMultimodalLM: "BUG in fake mode: M-RoPE sizes from `image_grid_thw` values",
}


@pytest.mark.parametrize("auto, model_type, mode", _heads())
def test_fake_forward(
    request: pytest.FixtureRequest, auto: type, model_type: str, mode
):
    if auto not in HEAD_RULES:
        pytest.skip("no signature")

    if reason := _FORWARD_FAILS.get(auto):
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    model_type = _FORWARD_MODELS.get(auto, model_type)
    with mode():
        model = auto.from_config(CONFIG_MAPPING[model_type]()).eval()

    with _FORWARD_MODES.get(auto, hf_fake_mode)():
        inputs = _inputs(auto, model.config)
        op = HfFwdOp(ValueOp(T.BatchFeature(inputs)), model=model, head=auto)
        out = op()

    op.__domain__.check(out)


@pytest.mark.parametrize(
    "auto, model_type",
    [
        # Same head, a different output layout than the init test's model.
        (T.AutoModelForUniversalSegmentation, "detr"),
    ],
)
def test_fake_forward_detr(auto: type, model_type: str, timm):
    with hf_fake_mode():
        model = auto.from_config(CONFIG_MAPPING[model_type]()).eval()
        inputs = _inputs(auto, model.config)
        op = HfFwdOp(ValueOp(T.BatchFeature(inputs)), model=model, head=auto)
        out = op()

    op.__domain__.check(out)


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
