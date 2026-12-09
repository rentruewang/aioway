# Copyright (c) AIoWay Authors - All Rights Reserved

"`HEAD_RULES`: `AutoModelFor*` -> `config -> HeadSig`, see `tickets/hf/hf-signatures.md`."

import dataclasses as dcls
import typing

import transformers

from aioway._utils import TypeRuleList, type_rule_list

from ..domains import (
    AxisOrdering,
    DictDomain,
    Domain,
    PureDomain,
    boxes_domain,
    dict_domain,
    dist_domain,
    float_tensor_domain,
    grid_domain,
    image_domain,
    int_range_domain,
    mask_domain,
    padded_set_domain,
    pixel_mask_domain,
    spectrogram_domain,
    tdict_domain,
    tokens_domain,
    video_domain,
    wave_domain,
)
from ..domains.core import ListKindDomain, TDictDomain
from ..domains.utils import seq

__all__ = ["HEAD_RULES", "HeadSig"]


@dcls.dataclass(frozen=True)
class HeadSig:
    "A head's signature: the input dict's domain (= `forward` kwargs), the output domain."

    input: DictDomain
    "A `dict_domain` of `forward` kwargs, e.g. a tokenizer's `BatchEncoding`."

    output: Domain
    "`seq` / `set` wrappers (1 list dim each) around a tdict: its keys = `ModelOutput` fields kept."

    def unwrap(self) -> tuple[int, typing.Any]:
        "List dims after batch, and the innermost tdict domain."

        ndim, dom = 0, self.output
        while isinstance(dom, ListKindDomain):
            ndim, dom = ndim + 1, dom.inner
        assert isinstance(dom, TDictDomain), dom
        return ndim, dom


HEAD_RULES: TypeRuleList[typing.Any, HeadSig] = type_rule_list()
"`AutoModelFor*` -> `config -> HeadSig`. Heads sharing a contract share a rule (`HEAD_RULES.groups()`)."

_T = transformers


# Domain shorthands, see `tickets/hf/hf-signatures.md`.


def _vocab(config) -> int:
    return config.get_text_config().vocab_size


def _tokens(config) -> PureDomain:
    return tokens_domain(_vocab(config))


def _bitokens(config) -> PureDomain:
    return seq(int_range_domain(0, _vocab(config) - 1), AxisOrdering.SPATIAL)


def _text(ids: PureDomain, **more: PureDomain) -> DictDomain:
    "A tokenizer's output: `input_ids`, optional `attention_mask`."

    return dict_domain(
        {"input_ids": ids, **more}, optional={"attention_mask": mask_domain()}
    )


def _pixels(**more: PureDomain) -> DictDomain:
    "An image processor's output: `pixel_values`, optional `pixel_mask`."

    return dict_domain(
        {"pixel_values": image_domain(), **more},
        optional={"pixel_mask": pixel_mask_domain()},
    )


def _wave() -> DictDomain:
    "A feature extractor's raw audio: `input_values`, optional `attention_mask`."

    return dict_domain(
        {"input_values": wave_domain(16_000)},
        optional={"attention_mask": mask_domain()},
    )


def _st(**fields: PureDomain) -> PureDomain:
    return tdict_domain(fields)


def _vec(n: int = -1) -> PureDomain:
    "A float vector `[n]`, e.g. an embedding."

    return seq(float_tensor_domain(), length=n)


def _ints() -> PureDomain:
    return int_range_domain(0, 2**31 - 1)


def _labels(config) -> PureDomain:
    return dist_domain(config.num_labels)


# Config names vary per model; layouts follow HF (no transposes).


# PoolOp: list -> item ====


@HEAD_RULES.register_type(_T.AutoModelForSequenceClassification)
def _pool_tokens(config) -> HeadSig:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSig(_text(_tokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForNextSentencePrediction)
def _next_sentence(config) -> HeadSig:
    out = _st(logits=dist_domain(2))
    return HeadSig(_text(_tokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForImageClassification)
def _pool_image(config) -> HeadSig:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSig(_pixels(), out)


@HEAD_RULES.register_type(_T.AutoModelForVideoClassification)
def _pool_video(config) -> HeadSig:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSig(dict_domain({"pixel_values": video_domain()}), out)


@HEAD_RULES.register_type(_T.AutoModelForAudioClassification)
def _pool_wave(config) -> HeadSig:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSig(_wave(), out)


# SeqOp: list -> list ====


@HEAD_RULES.register_type(_T.AutoModelForCausalLM)
def _causal_lm(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    return HeadSig(_text(_tokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForMaskedLM)
def _masked_lm(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.SPATIAL)
    return HeadSig(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForTokenClassification)
def _token_cls(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(config.num_labels)), AxisOrdering.SPATIAL)
    return HeadSig(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForQuestionAnswering)
def _qa(config) -> HeadSig:
    f = float_tensor_domain()
    out = seq(_st(start_logits=f, end_logits=f), AxisOrdering.SPATIAL)
    return HeadSig(_text(_bitokens(config)), out)


@HEAD_RULES.register_type((_T.AutoModelForImageTextToText, _T.AutoModelForMultimodalLM))
def _vlm(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    return HeadSig(_text(_tokens(config), pixel_values=image_domain()), out)


@HEAD_RULES.register_type(_T.AutoModelForSeq2SeqLM)
def _seq2seq(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    ins = _text(_tokens(config), decoder_input_ids=_tokens(config))
    return HeadSig(ins, out)


@HEAD_RULES.register_type(_T.AutoModelForSpeechSeq2Seq)
def _speech2text(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    spec = spectrogram_domain(config.num_mel_bins, 16_000)
    ins = dict_domain(
        {"input_features": spec, "decoder_input_ids": _tokens(config)},
        optional={
            "attention_mask": mask_domain(),
            "decoder_attention_mask": mask_domain(),
        },
    )
    return HeadSig(ins, out)


@HEAD_RULES.register_type(_T.AutoModelForCTC)
def _ctc(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    return HeadSig(_wave(), out)


@HEAD_RULES.register_type(_T.AutoModelForAudioFrameClassification)
def _frame_cls(config) -> HeadSig:
    out = seq(_st(logits=dist_domain(config.num_labels)), AxisOrdering.TEMPORAL)
    return HeadSig(_wave(), out)


# SetOp: list -> padded set ====


@HEAD_RULES.register_type(_T.AutoModelForObjectDetection)
def _detection(config) -> HeadSig:
    slot = _st(logits=dist_domain(config.num_labels + 1), pred_boxes=boxes_domain())
    # Config names vary per model (DETR `num_queries`, YOLOS `num_detection_tokens`).
    q = getattr(config, "num_queries", None) or getattr(
        config, "num_detection_tokens", -1
    )
    out = padded_set_domain(slot, q)
    return HeadSig(_pixels(), out)


# PoolOp: more ====


@HEAD_RULES.register_type(_T.AutoModelForAudioXVector)
def _xvector(config) -> HeadSig:
    # HF quirk: `logits` are `[xvector_output_dim]`, not `[num_labels]`.
    d = config.xvector_output_dim
    out = _st(logits=_vec(d), embeddings=_vec(d))
    return HeadSig(_wave(), out)


@HEAD_RULES.register_type(_T.AutoModelForMultipleChoice)
def _choice(config) -> HeadSig:
    # n candidates per example, `[n, T]`.
    ins = dict_domain(
        {"input_ids": seq(_tokens(config))},
        optional={"attention_mask": seq(mask_domain())},
    )
    return HeadSig(ins, _st(logits=_vec()))


@HEAD_RULES.register_type(_T.AutoModelForVisualQuestionAnswering)
def _vqa(config) -> HeadSig:
    ins = _text(_tokens(config), pixel_values=image_domain())
    return HeadSig(ins, _st(logits=_labels(config)))


@HEAD_RULES.register_type(_T.AutoModelForZeroShotImageClassification)
def _zero_shot_image(config) -> HeadSig:
    # `input_ids` are the n label texts, own batch `[n, T]`, shared by images.
    ins = _text(_tokens(config), pixel_values=image_domain())
    return HeadSig(ins, _st(logits_per_image=_vec()))


@HEAD_RULES.register_type(_T.AutoModelForPreTraining)
def _pretraining(config) -> HeadSig:
    # Mixed list dims (per token, per text): pool, with a nested seq.
    out = _st(
        prediction_logits=seq(dist_domain(_vocab(config)), AxisOrdering.SPATIAL),
        seq_relationship_logits=dist_domain(2),
    )
    return HeadSig(_text(_bitokens(config)), out)


# Dense: image -> grid, pool with the grid as the field ====


def _grid() -> PureDomain:
    return grid_domain(float_tensor_domain())


@HEAD_RULES.register_type(_T.AutoModelForDepthEstimation)
def _depth(config) -> HeadSig:
    return HeadSig(_pixels(), _st(predicted_depth=_grid()))


@HEAD_RULES.register_type(_T.AutoModelForNormalEstimation)
def _normals(config) -> HeadSig:
    return HeadSig(_pixels(), _st(normals=image_domain()))


@HEAD_RULES.register_type(_T.AutoModelForPointmapEstimation)
def _pointmap(config) -> HeadSig:
    return HeadSig(_pixels(), _st(pointmaps=image_domain()))


@HEAD_RULES.register_type(_T.AutoModelForImageMatting)
def _matting(config) -> HeadSig:
    # `pixel_values` = image + trimap channels.
    return HeadSig(_pixels(), _st(alphas=image_domain()))


@HEAD_RULES.register_type(_T.AutoModelForSemanticSegmentation)
def _semantic_seg(config) -> HeadSig:
    logits = seq(_grid(), AxisOrdering.DISTRIBUTION, config.num_labels)
    return HeadSig(_pixels(), _st(logits=logits))


@HEAD_RULES.register_type(_T.AutoModelForImageToImage)
def _image_to_image(config) -> HeadSig:
    return HeadSig(_pixels(), _st(reconstruction=image_domain()))


@HEAD_RULES.register_type(_T.AutoModelForMaskedImageModeling)
def _masked_image(config) -> HeadSig:
    ins = dict_domain(
        {"pixel_values": image_domain()},
        optional={"bool_masked_pos": mask_domain()},
    )
    return HeadSig(ins, _st(reconstruction=image_domain()))


@HEAD_RULES.register_type(_T.AutoModelForPoseEstimation)
def _pose(config) -> HeadSig:
    # `pixel_values` are person crops (the processor crops boxes); `[K, h, w]` per crop.
    ins = dict_domain(
        {"pixel_values": image_domain()},
        optional={"dataset_index": _ints()},
    )
    return HeadSig(ins, _st(heatmaps=seq(_grid(), length=config.num_labels)))


@HEAD_RULES.register_type(_T.AutoModelForKeypointMatching)
def _kp_matching(config) -> HeadSig:
    # An image pair `[2, C, H, W]` -> per image `[2, K]`, -1 = unmatched.
    out = _st(
        matches=seq(seq(int_range_domain(-1, 2**31 - 1)), length=2),
        matching_scores=seq(seq(float_tensor_domain()), length=2),
    )
    return HeadSig(dict_domain({"pixel_values": seq(image_domain(), length=2)}), out)


# SeqOp: more ====


@HEAD_RULES.register_type(_T.AutoModelForTextEncoding)
def _text_encoding(config) -> HeadSig:
    hidden = _vec(config.get_text_config().hidden_size)
    out = seq(_st(last_hidden_state=hidden), AxisOrdering.SPATIAL)
    return HeadSig(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(_T.AutoModelForDocumentQuestionAnswering)
def _doc_qa(config) -> HeadSig:
    f = float_tensor_domain()
    out = seq(_st(start_logits=f, end_logits=f), AxisOrdering.SPATIAL)
    # LayoutLM: a box per token, `[T, 4]`.
    ins = _text(_bitokens(config), bbox=seq(boxes_domain(), AxisOrdering.SPATIAL))
    return HeadSig(ins, out)


@HEAD_RULES.register_type(_T.AutoModelForTableQuestionAnswering)
def _table_qa(config) -> HeadSig:
    # TAPAS: 7 token types per token (row, column, rank...). `logits_aggregation` dropped (per text).
    types = seq(seq(_ints(), length=7), AxisOrdering.SPATIAL)
    ins = _text(_bitokens(config), token_type_ids=types)
    return HeadSig(ins, seq(_st(logits=float_tensor_domain()), AxisOrdering.SPATIAL))


@HEAD_RULES.register_type(
    (_T.AutoModelForTextRecognition, _T.AutoModelForTableRecognition)
)
def _recognition(config) -> HeadSig:
    # ? OCR: an image -> a vector (char logits) per step.
    out = seq(_st(last_hidden_state=_vec()), AxisOrdering.TEMPORAL)
    return HeadSig(_pixels(), out)


@HEAD_RULES.register_type(_T.AutoModelForAudioTokenization)
def _codec(config) -> HeadSig:
    # DAC: `[1, S]` in, `[n_cb, frames]` codes out.
    wave = seq(wave_domain(config.sampling_rate), length=1)
    ids = int_range_domain(0, config.codebook_size - 1)
    codes = seq(seq(ids, AxisOrdering.TEMPORAL), length=config.n_codebooks)
    return HeadSig(dict_domain({"input_values": wave}), _st(audio_codes=codes))


@HEAD_RULES.register_type((_T.AutoModelForRNNT, _T.AutoModelForTDT))
def _transducer(config) -> HeadSig:
    # ? NeMo layout `[frames, bins]`; blank is inside `vocab_size`.
    ins = dict_domain(
        {
            "input_features": seq(_vec(), AxisOrdering.TEMPORAL),
            "decoder_input_ids": _tokens(config),
        },
        optional={"attention_mask": mask_domain()},
    )
    return HeadSig(ins, _st(logits=float_tensor_domain()))


@HEAD_RULES.register_type(_T.AutoModelForTextToSpectrogram)
def _text_to_spec(config) -> HeadSig:
    # FastSpeech2: `[frames, bins]`.
    spec = seq(_vec(config.num_mel_bins), AxisOrdering.TEMPORAL)
    return HeadSig(_text(_tokens(config)), _st(spectrogram=spec))


@HEAD_RULES.register_type(_T.AutoModelForTimeSeriesPrediction)
def _forecast(config) -> HeadSig:
    f = float_tensor_domain()
    ins = dict_domain(
        {"past_values": seq(f, AxisOrdering.TEMPORAL)},
        optional={"freq": int_range_domain(0, 2)},
    )
    mean = seq(f, AxisOrdering.TEMPORAL, config.horizon_length)
    return HeadSig(ins, _st(mean_predictions=mean))


# SetOp: more ====


def _queries(config) -> int:
    return getattr(config, "num_queries", -1)


@HEAD_RULES.register_type(_T.AutoModelForImageSegmentation)
def _panoptic(config) -> HeadSig:
    slot = _st(
        logits=dist_domain(config.num_labels + 1),
        pred_boxes=boxes_domain(),
        pred_masks=_grid(),
    )
    return HeadSig(_pixels(), padded_set_domain(slot, _queries(config)))


@HEAD_RULES.register_type(
    (_T.AutoModelForUniversalSegmentation, _T.AutoModelForInstanceSegmentation)
)
def _mask_queries(config) -> HeadSig:
    slot = _st(
        class_queries_logits=dist_domain(config.num_labels + 1),
        masks_queries_logits=_grid(),
    )
    return HeadSig(_pixels(), padded_set_domain(slot, _queries(config)))


@HEAD_RULES.register_type(_T.AutoModelForKeypointDetection)
def _keypoints(config) -> HeadSig:
    slot = _st(
        keypoints=seq(float_tensor_domain(), length=2),
        scores=float_tensor_domain(),
        descriptors=_vec(),
        mask=int_range_domain(0, 1),
    )
    return HeadSig(_pixels(), padded_set_domain(slot, config.max_keypoints))


@HEAD_RULES.register_type(_T.AutoModelForMaskGeneration)
def _sam(config) -> HeadSig:
    # SAM: a slot per prompt, each 3 candidate masks `[3, h, w]` ranked by `iou_scores`.
    f = float_tensor_domain()
    ins = dict_domain(
        {"pixel_values": image_domain()},
        optional={
            "input_points": seq(seq(seq(f, length=2))),
            "input_labels": seq(seq(int_range_domain(-10, 1))),
            "input_boxes": seq(boxes_domain()),
        },
    )
    slot = _st(pred_masks=seq(grid_domain(f)), iou_scores=seq(f))
    return HeadSig(ins, padded_set_domain(slot))


@HEAD_RULES.register_type(_T.AutoModelForZeroShotObjectDetection)
def _zero_shot_det(config) -> HeadSig:
    # `input_ids` are n queries per image, `[B * n, T]`; logits `[Q, n]`.
    ins = _text(_tokens(config), pixel_values=image_domain())
    slot = _st(logits=_vec(), pred_boxes=boxes_domain())
    return HeadSig(ins, padded_set_domain(slot))


# Not registered:
# - Decision (`jev`): `forward` returns a bare tensor, no fields to key.
# - TextToWaveform (`bark`): no `forward`, only `generate`.
