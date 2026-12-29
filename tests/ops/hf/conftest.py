# Copyright (c) AIoWay Authors - All Rights Reserved

"HF heads under test (the `head` fixture) and their fake `forward` kwargs (the `inputs` fixture)."

import contextlib
import dataclasses as dcls
import math
import typing
from collections import abc as cabc
from importlib import util

import pytest
import torch
import transformers as T
from torch import cuda, ops
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway._utils import DictRuleList, seq_rule_list, type_rule_list
from aioway.ops import Autos, hf_fake_mode, hf_faten_rules
from aioway.t import device_mode, fake_mode, route_faten_mode

B, L = 2, 8
"Batch size, sequence length of the fake inputs."

_TINY = "hf-tiny-v2/tiny-random-"
"Tiny random checkpoints on the Hub, `_TINY + <model class>`."

Mode = cabc.Callable[[], typing.ContextManager]


# heads ====


class _NoTokenizer:
    "Skips the tokenizer, only the model is tested."

    @classmethod
    def from_pretrained(cls, name: str) -> None:
        return None


@dcls.dataclass(frozen=True)
class Head:
    "A head under test: its auto class, a model type it maps to, the modes to build / run it in."

    auto: type
    "E.g. `transformers.AutoModelForSequenceClassification`."

    model_type: str
    "E.g. `bert`, the config of the fake tests."

    init: Mode = fake_mode
    "Entered while building the model."

    forward: Mode = hf_fake_mode
    "Entered while running the model."

    config: dict[str, typing.Any] = dcls.field(default_factory=dict)
    "Config overrides of the fake tests."

    fail: str | None = None
    "Why building the default config fails, if it does."

    @property
    def autos(self) -> Autos:
        return Autos(self.auto, _NoTokenizer, self.init)

    @property
    def repo(self) -> str:
        "The tiny random checkpoint on the Hub."

        model: typing.Any = self.auto._model_mapping[
            type(CONFIG_MAPPING[self.model_type]())
        ]
        return _TINY + model.__name__


def _head(head: Head, needs: str = ""):
    "A `Head` param, skipped if it needs a package not installed."

    marks = []
    if needs and util.find_spec(needs) is None:
        marks.append(pytest.mark.skip(reason=f"needs `{needs}`"))

    return pytest.param(
        head, id=head.auto.__name__.removeprefix("AutoModelFor"), marks=marks
    )


def _heads():
    "Every `AutoModelFor*` head."

    # Plain fake mode.
    yield _head(
        Head(T.AutoModelForAudioClassification, "audio-spectrogram-transformer")
    )
    yield _head(Head(T.AutoModelForAudioFrameClassification, "data2vec-audio"))
    yield _head(Head(T.AutoModelForAudioXVector, "data2vec-audio"))
    yield _head(Head(T.AutoModelForCTC, "data2vec-audio"))
    yield _head(Head(T.AutoModelForCausalLM, "gpt2"))
    yield _head(Head(T.AutoModelForDecision, "jev"))
    yield _head(Head(T.AutoModelForDepthEstimation, "dpt"))
    yield _head(Head(T.AutoModelForDocumentQuestionAnswering, "layoutlm"))
    yield _head(Head(T.AutoModelForImageTextToText, "cosmos3_edge"))
    yield _head(Head(T.AutoModelForKeypointDetection, "superpoint"))
    yield _head(Head(T.AutoModelForKeypointMatching, "efficientloftr"))
    yield _head(Head(T.AutoModelForMaskGeneration, "sam"))
    yield _head(Head(T.AutoModelForMaskedImageModeling, "swin"))
    yield _head(Head(T.AutoModelForMaskedLM, "bert"))
    yield _head(Head(T.AutoModelForMultimodalLM, "cosmos3_edge"))
    yield _head(Head(T.AutoModelForMultipleChoice, "bert"))
    yield _head(Head(T.AutoModelForNextSentencePrediction, "bert"))
    yield _head(Head(T.AutoModelForObjectDetection, "yolos"))
    yield _head(Head(T.AutoModelForPreTraining, "bert"))
    yield _head(Head(T.AutoModelForQuestionAnswering, "bert"))
    yield _head(Head(T.AutoModelForRNNT, "nemotron3_5_asr"))
    yield _head(Head(T.AutoModelForSemanticSegmentation, "dpt"))
    yield _head(Head(T.AutoModelForSeq2SeqLM, "t5"))
    yield _head(Head(T.AutoModelForSequenceClassification, "bert"))
    yield _head(Head(T.AutoModelForSpeechSeq2Seq, "whisper"))
    yield _head(Head(T.AutoModelForTDT, "parakeet_tdt"))
    yield _head(Head(T.AutoModelForTableQuestionAnswering, "tapas"))
    yield _head(Head(T.AutoModelForTextEncoding, "bert"))
    yield _head(Head(T.AutoModelForTextRecognition, "pp_ocrv5_mobile_rec"))
    # FastSpeech2 length regulator: `max(sum(durations)).item()` sizes the frames
    # `repeat_interleave` makes (1 per token, `L`), so `.item()` must be `L`.
    yield _head(
        Head(
            T.AutoModelForTextToSpectrogram,
            "fastspeech2_conformer",
            forward=lambda: route_faten_mode(_int_item_rules(L)),
        )
    )
    # Not Bark: it has no `forward` (only `generate`). VITS is the plain text -> waveform model.
    yield _head(Head(T.AutoModelForTextToWaveform, "vits"))
    yield _head(Head(T.AutoModelForTimeSeriesPrediction, "timesfm"))
    yield _head(Head(T.AutoModelForTokenClassification, "bert"))
    yield _head(Head(T.AutoModelForUniversalSegmentation, "mask2former"))
    yield _head(Head(T.AutoModelForVideoClassification, "videomae"))
    yield _head(Head(T.AutoModelForVisualQuestionAnswering, "vilt"))
    yield _head(Head(T.AutoModelForZeroShotImageClassification, "clip"))
    yield _head(Head(T.AutoModelForZeroShotObjectDetection, "owlvit"))

    # Init loops on a bool `.item()` (e.g. `trunc_normal_` resampling): alternate it.
    alt = hf_fake_mode
    yield _head(Head(T.AutoModelForAudioTokenization, "dac", init=alt))
    yield _head(Head(T.AutoModelForImageClassification, "vit", init=alt))
    yield _head(Head(T.AutoModelForImageToImage, "swin2sr", init=alt))
    yield _head(Head(T.AutoModelForInstanceSegmentation, "rf_detr", init=alt))
    yield _head(Head(T.AutoModelForNormalEstimation, "tipsv2_dpt", init=alt))
    yield _head(Head(T.AutoModelForPoseEstimation, "vitpose", init=alt))

    # Optional dependency `timm`: skipped if not installed.
    yield _head(Head(T.AutoModelForImageSegmentation, "detr"), needs="timm")

    # BUG inside HF: default config doesn't build, also in real mode.
    bug = "BUG inside HF: default config doesn't build, also in real mode"
    yield _head(Head(T.AutoModelForImageMatting, "vitmatte", fail=bug))
    yield _head(Head(T.AutoModelForPointmapEstimation, "sapiens2", fail=bug))

    # BUG in fake mode: `.to()` in init swaps params, fake params have weakrefs.
    bug = "BUG in fake mode: can't swap `Linear.weight`"
    yield _head(Head(T.AutoModelForTableRecognition, "slanext", fail=bug))


@pytest.fixture(params=_heads())
def head(request: pytest.FixtureRequest) -> Head:
    "Every `AutoModelFor*` head."

    return request.param


@pytest.fixture
def heads() -> list[Head]:
    return [typing.cast(Head, p.values[0]) for p in _heads()]


# Whisper: fake mode breaks its `generate` (float `[B, 1]` out, real is int `[B, 2]`), so real small config.
_WHISPER = dict(
    d_model=16,
    encoder_layers=1,
    decoder_layers=1,
    encoder_attention_heads=2,
    decoder_attention_heads=2,
    encoder_ffn_dim=32,
    decoder_ffn_dim=32,
)


def _gens():
    "Heads with `generate`, fake models (VLMs: not in fake mode, M-RoPE sizes from `image_grid_thw` values)."

    for auto, model_type in [
        (T.AutoModelForCausalLM, "gpt2"),
        (T.AutoModelForCausalLM, "llama"),
        (T.AutoModelForSeq2SeqLM, "t5"),
        (T.AutoModelForSeq2SeqLM, "bart"),
    ]:
        yield pytest.param(Head(auto, model_type, init=hf_fake_mode), id=model_type)

    real = contextlib.nullcontext
    whisper = Head(T.AutoModelForSpeechSeq2Seq, "whisper", real, real, _WHISPER)
    # BUG inside HF: random weights may generate only pads, HF strips them all, then reads `[-1]`.
    flaky = pytest.mark.xfail(
        raises=IndexError, reason="BUG inside HF: all pads output", strict=False
    )
    yield pytest.param(whisper, id="whisper", marks=flaky)


@pytest.fixture(params=list(_gens()))
def gen(request: pytest.FixtureRequest) -> Head:
    "Heads with `generate`."

    return request.param


@pytest.fixture
def timm():
    return pytest.importorskip("timm")


@pytest.fixture
def only_cuda() -> cabc.Iterator[torch.device]:
    "CUDA if available, else CPU. Also the default device of new tensors while active."

    if cuda.is_available():
        with device_mode("cuda") as device:
            yield device
    else:
        pytest.skip("No cuda for long running tests.")


# inputs ====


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


_INPUTS: DictRuleList[typing.Any, dict, type] = type_rule_list()
"`forward` kwargs per head, if not the common keys of its signature."


@_INPUTS.register(T.AutoModelForMultipleChoice)
def _choice_inputs(config) -> dict:
    return {"input_ids": _ids(config, B, 2, L)}


@_INPUTS.register(T.AutoModelForVideoClassification)
def _video_inputs(config) -> dict:
    return {"pixel_values": _image(config, B, _cfg(config, "num_frames", 16))}


@_INPUTS.register(T.AutoModelForKeypointMatching)
def _pair_inputs(config) -> dict:
    # EfficientLoFTR: coarse attention over every grid cell, keep the grid 16 x 16.
    s = 16 * math.prod(config.stage_stride)
    return {"pixel_values": torch.rand(B, 2, 3, s, s)}


@_INPUTS.register(T.AutoModelForAudioTokenization)
def _codec_inputs(config) -> dict:
    return {"input_values": torch.rand(B, 1, 16_000)}


@_INPUTS.register(T.AutoModelForSpeechSeq2Seq)
def _speech_inputs(config) -> dict:
    return {
        # Whisper: `2 * max_source_positions` frames (convs stride 2), 3000 for the default config.
        "input_features": torch.rand(
            B, config.num_mel_bins, 2 * config.max_source_positions
        ),
        "decoder_input_ids": _ids(config, B, 4),
    }


@_INPUTS.register(T.AutoModelForTableQuestionAnswering)
def _table_inputs(config) -> dict:
    return {
        "input_ids": _ids(config, B, L),
        "token_type_ids": torch.zeros(B, L, 7, dtype=torch.long),
    }


@_INPUTS.register(T.AutoModelForDocumentQuestionAnswering)
def _doc_inputs(config) -> dict:
    return {
        "input_ids": _ids(config, B, L),
        "bbox": torch.zeros(B, L, 4, dtype=torch.long),
    }


@_INPUTS.register(T.AutoModelForAudioClassification)
def _ast_inputs(config) -> dict:
    # AST (the test model): a spectrogram `[frames, bins]`, not a wave.
    return {"input_values": torch.rand(B, config.max_length, config.num_mel_bins)}


@_INPUTS.register(T.AutoModelForTextRecognition)
def _ocr_inputs(config) -> dict:
    # PP-OCR default config pools height / 24 with a 3-row kernel: height >= 72.
    return {"pixel_values": torch.rand(B, 3, 72, 320)}


@_INPUTS.register(T.AutoModelForInstanceSegmentation)
def _rf_detr_inputs(config) -> dict:
    # RF-DETR windows: patch grid (size / patch) divisible by `num_windows`.
    bc = config.backbone_config
    s = bc.patch_size * bc.num_windows * 10
    return {"pixel_values": torch.rand(B, 3, s, s)}


@_INPUTS.register(T.AutoModelForDecision)
def _jev_inputs(config) -> dict:
    # Jev: a batch of one prompt; 2 questions at token 3 (2 options) and 6 (3 options).
    return {
        "input_ids": _ids(config, 1, L),
        "marks": torch.tensor([[3, 6]]),
        "num_options": torch.tensor([[2, 3]]),
        "question_type_ids": torch.tensor([[0, 2]]),
    }


@_INPUTS.register(T.AutoModelForImageTextToText, T.AutoModelForMultimodalLM)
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


def _inputs(autos: Autos, config) -> dict:
    "`forward` kwargs: `_INPUTS` if registered, else the required keys of `autos.sign`'s input."

    if autos.model in _INPUTS:
        return _INPUTS[autos.model](config)

    common = {
        "input_ids": lambda: _ids(config, B, L),
        "decoder_input_ids": lambda: _ids(config, B, 4),
        "pixel_values": lambda: _image(config, B),
        "input_values": lambda: torch.rand(B, 16_000),
        "input_features": lambda: torch.rand(B, 100, _cfg(config, "num_mel_bins", 80)),
        "past_values": lambda: torch.rand(B, 64),
    }
    return {k: common[k]() for k in autos.sign(config).input.fields}


@pytest.fixture
def inputs() -> cabc.Callable[[Autos, typing.Any], dict]:
    "`(autos, config) -> forward kwargs`, sized from `config`. Fake or real per the active mode."

    return _inputs


def _int_item_rules(n: int):
    "`hf_faten_rules`, but an int `.item()` is `n` (e.g. a length that must match a tensor's)."

    def is_int_item(thunk) -> bool:
        if thunk.func is not ops.aten._local_scalar_dense.default:
            return False
        (x,) = thunk.args
        return not (
            x.dtype.is_floating_point or x.dtype.is_complex or x.dtype == torch.bool
        )

    return seq_rule_list((is_int_item, lambda _: n), *hf_faten_rules().rules())
