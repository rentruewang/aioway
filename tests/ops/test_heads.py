# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib
from importlib import util

import pytest
import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway.ops import Autos, alt_bool_fake_mode, from_fake_pretrained
from aioway.t import all_fake, fake_mode

_CONFIG = "default config doesn't build, also in real mode"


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

    yield _head(
        transformers.AutoModelForAudioClassification, "audio-spectrogram-transformer"
    )
    yield _head(transformers.AutoModelForAudioFrameClassification, "data2vec-audio")
    yield _head(
        transformers.AutoModelForAudioTokenization, "dac", mode=alt_bool_fake_mode
    )
    yield _head(transformers.AutoModelForAudioXVector, "data2vec-audio")
    yield _head(transformers.AutoModelForCTC, "data2vec-audio")
    yield _head(transformers.AutoModelForCausalLM, "gpt2")
    yield _head(transformers.AutoModelForDecision, "jev")
    yield _head(transformers.AutoModelForDepthEstimation, "dpt")
    yield _head(transformers.AutoModelForDocumentQuestionAnswering, "layoutlm")
    yield _head(
        transformers.AutoModelForImageClassification, "vit", mode=alt_bool_fake_mode
    )
    yield _head(transformers.AutoModelForImageMatting, "vitmatte", fail=_CONFIG)
    yield _head(transformers.AutoModelForImageSegmentation, "detr", needs="timm")
    yield _head(transformers.AutoModelForImageTextToText, "cosmos3_edge")
    yield _head(
        transformers.AutoModelForImageToImage, "swin2sr", mode=alt_bool_fake_mode
    )
    yield _head(
        transformers.AutoModelForInstanceSegmentation,
        "rf_detr",
        mode=alt_bool_fake_mode,
    )
    yield _head(transformers.AutoModelForKeypointDetection, "superpoint")
    yield _head(transformers.AutoModelForKeypointMatching, "efficientloftr")
    yield _head(transformers.AutoModelForMaskGeneration, "sam")
    yield _head(transformers.AutoModelForMaskedImageModeling, "swin")
    yield _head(transformers.AutoModelForMaskedLM, "bert")
    yield _head(transformers.AutoModelForMultimodalLM, "cosmos3_edge")
    yield _head(transformers.AutoModelForMultipleChoice, "bert")
    yield _head(transformers.AutoModelForNextSentencePrediction, "bert")
    yield _head(
        transformers.AutoModelForNormalEstimation, "tipsv2_dpt", mode=alt_bool_fake_mode
    )
    yield _head(transformers.AutoModelForObjectDetection, "yolos")
    yield _head(transformers.AutoModelForPointmapEstimation, "sapiens2", fail=_CONFIG)
    yield _head(
        transformers.AutoModelForPoseEstimation, "vitpose", mode=alt_bool_fake_mode
    )
    yield _head(transformers.AutoModelForPreTraining, "bert")
    yield _head(transformers.AutoModelForQuestionAnswering, "bert")
    yield _head(transformers.AutoModelForRNNT, "nemotron3_5_asr")
    yield _head(transformers.AutoModelForSemanticSegmentation, "dpt")
    yield _head(transformers.AutoModelForSeq2SeqLM, "t5")
    yield _head(transformers.AutoModelForSequenceClassification, "bert")
    yield _head(transformers.AutoModelForSpeechSeq2Seq, "whisper")
    yield _head(transformers.AutoModelForTDT, "parakeet_tdt")
    yield _head(transformers.AutoModelForTableQuestionAnswering, "tapas")
    yield _head(
        transformers.AutoModelForTableRecognition,
        "slanext",
        fail="can't swap `Linear.weight` in fake mode",
    )
    yield _head(transformers.AutoModelForTextEncoding, "bert")
    yield _head(transformers.AutoModelForTextRecognition, "pp_ocrv5_mobile_rec")
    yield _head(transformers.AutoModelForTextToSpectrogram, "fastspeech2_conformer")
    yield _head(transformers.AutoModelForTextToWaveform, "bark")
    yield _head(transformers.AutoModelForTimeSeriesPrediction, "timesfm")
    yield _head(transformers.AutoModelForTokenClassification, "bert")
    yield _head(transformers.AutoModelForUniversalSegmentation, "mask2former")
    yield _head(transformers.AutoModelForVideoClassification, "videomae")
    yield _head(transformers.AutoModelForVisualQuestionAnswering, "vilt")
    yield _head(transformers.AutoModelForZeroShotImageClassification, "clip")
    yield _head(transformers.AutoModelForZeroShotObjectDetection, "owlvit")


class _NoTokenizer:
    "Skips the tokenizer, only the model is tested."

    @classmethod
    def from_pretrained(cls, name: str) -> None:
        return None


def test_all_heads():
    names = (n for n in dir(transformers) if n.startswith("AutoModelFor"))
    assert {p.values[0] for p in _heads()} == {getattr(transformers, n) for n in names}


@pytest.mark.parametrize("auto, model_type, mode", _heads())
def test_fake(tmp_path: pathlib.Path, auto: type, model_type: str, mode):
    CONFIG_MAPPING[model_type]().save_pretrained(tmp_path)
    model, tokenizer = from_fake_pretrained(
        str(tmp_path), Autos(auto, _NoTokenizer, mode)
    )

    assert auto._model_mapping[type(model.config)] is type(model)
    assert all_fake(list(model.parameters()))
    assert tokenizer is None


def test_tokenizer(tmp_path: pathlib.Path):
    transformers.BertConfig(vocab_size=8).save_pretrained(tmp_path)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hi", "a", "b"])
    )
    transformers.BertTokenizer(str(vocab)).save_pretrained(tmp_path)

    _, tokenizer = from_fake_pretrained(
        str(tmp_path),
        Autos(
            transformers.AutoModelForSequenceClassification, transformers.AutoTokenizer
        ),
    )
    assert tokenizer("hi")["input_ids"] == [2, 5, 3]
