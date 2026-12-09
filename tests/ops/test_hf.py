# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib
from importlib import util

import pytest
import torch
import transformers as T
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway.ops import (
    HEAD_RULES,
    Autos,
    HfFwdOp,
    ValueOp,
    from_fake_pretrained,
    hf_fake_mode,
)
from aioway.t import all_fake, fake_mode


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


_SIZE = "needs the processor: image size / image tokens are per checkpoint"
_FORWARD_FAILS = {
    # Input domain is per model, not per head: AST's `input_values` is a spectrogram.
    T.AutoModelForAudioClassification: "AST: `input_values` is `[frames, bins]`",
    # Length regulator: `.item()` placeholder (1) disagrees with `repeat_interleave` length.
    T.AutoModelForTextToSpectrogram: "BUG in fake mode: placeholders disagree",
    T.AutoModelForImageTextToText: _SIZE,
    T.AutoModelForMultimodalLM: _SIZE,
    T.AutoModelForTextRecognition: _SIZE,
    T.AutoModelForInstanceSegmentation: _SIZE,
}


@pytest.mark.parametrize("auto, model_type, mode", _heads())
def test_fake_forward(
    request: pytest.FixtureRequest, auto: type, model_type: str, mode
):
    if auto not in HEAD_RULES:
        pytest.skip("no signature")

    if reason := _FORWARD_FAILS.get(auto):
        request.applymarker(pytest.mark.xfail(reason=reason, strict=True))

    with mode():
        model = auto.from_config(CONFIG_MAPPING[model_type]()).eval()

    with hf_fake_mode():
        inputs = _inputs(auto, model.config)
        op = HfFwdOp(ValueOp(T.BatchFeature(inputs)), model=model, head=auto)
        out = op()

    op.__domain__.check(out)
