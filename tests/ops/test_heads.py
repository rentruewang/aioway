# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib
from importlib import util

import pytest
import transformers as T
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from aioway.ops import Autos, alt_bool_fake_mode, from_fake_pretrained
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
    alt = alt_bool_fake_mode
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
def test_fake(tmp_path: pathlib.Path, auto: type, model_type: str, mode):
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
