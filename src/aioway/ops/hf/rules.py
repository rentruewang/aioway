# Copyright (c) AIoWay Authors - All Rights Reserved

"`HEAD_RULES`: `AutoModelFor*` -> `config -> HeadSig`, see `tickets/hf/hf-signatures.md`."

import dataclasses as dcls
import typing

import transformers as T

from aioway._utils import TypeRuleList, type_rule_list
from aioway.ops.domains import (
    AxisOrdering,
    DictDomain,
    Domain,
    ListKindDomain,
    TDictDomain,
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
from aioway.ops.domains.utils import seq

__all__ = ["HEAD_RULES", "HeadSignIO"]


HEAD_RULES: TypeRuleList[typing.Any, HeadSignIO] = type_rule_list()
"`AutoModelFor*` -> `config -> HeadSig`. Heads sharing a contract share a rule (`HEAD_RULES.groups()`)."


@dcls.dataclass(frozen=True)
class HeadSignIO:
    "A head's signature: the input dict's domain (= `forward` kwargs), the output domain."

    input: DictDomain
    "A `dict_domain` of `forward` kwargs, e.g. a tokenizer's `BatchEncoding`."

    output: Domain
    "`seq` / `set` wrappers (1 list dim each) around a tdict: its keys = `ModelOutput` fields kept."

    def inner_most_domain_level(self):
        "List dims after batch, and the innermost tdict domain."

        ndim, dom = 0, self.output
        while isinstance(dom, ListKindDomain):
            ndim, dom = ndim + 1, dom.inner
        assert isinstance(dom, TDictDomain), dom
        return _DomainLevel(ndim, dom)


class _DomainLevel(typing.NamedTuple):
    "Get how many `level`s the `domain` is nested."

    level: int
    domain: TDictDomain


# Domain shorthands, see `tickets/hf/hf-signatures.md`.


def _vocab(config) -> int:
    return config.get_text_config().vocab_size


def _tokens(config) -> Domain:
    return tokens_domain(_vocab(config))


def _bitokens(config) -> Domain:
    return seq(int_range_domain(0, _vocab(config) - 1), AxisOrdering.SPATIAL)


def _text(
    ids: Domain, optional: dict[str, Domain] | None = None, **more: Domain
) -> DictDomain:
    "A tokenizer's output: `input_ids`, optional `attention_mask` (+ `optional`)."

    opt = {"attention_mask": mask_domain(), **(optional or {})}
    return dict_domain({"input_ids": ids, **more}, optional=opt)


def _pixels(**more: Domain) -> DictDomain:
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


def _st(**fields: Domain) -> Domain:
    return tdict_domain(fields)


def _vec(n: int = -1) -> Domain:
    "A float vector `[n]`, e.g. an embedding."

    return seq(float_tensor_domain(), length=n)


def _ints() -> Domain:
    return int_range_domain(0, 2**31 - 1)


def _labels(config) -> Domain:
    return dist_domain(config.num_labels)


# Config names vary per model; layouts follow HF (no transposes).


# PoolOp: list -> item ====


@HEAD_RULES.register_type(T.AutoModelForSequenceClassification)
def _pool_tokens(config) -> HeadSignIO:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSignIO(_text(_tokens(config)), out)


@HEAD_RULES.register_type(T.AutoModelForNextSentencePrediction)
def _next_sentence(config) -> HeadSignIO:
    out = _st(logits=dist_domain(2))
    types = seq(int_range_domain(0, 1), AxisOrdering.SPATIAL)
    ins = _text(_bitokens(config), optional={"token_type_ids": types})
    return HeadSignIO(ins, out)


@HEAD_RULES.register_type(T.AutoModelForImageClassification)
def _pool_image(config) -> HeadSignIO:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSignIO(_pixels(), out)


@HEAD_RULES.register_type(T.AutoModelForVideoClassification)
def _pool_video(config) -> HeadSignIO:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSignIO(dict_domain({"pixel_values": video_domain()}), out)


@HEAD_RULES.register_type(T.AutoModelForAudioClassification)
def _pool_wave(config) -> HeadSignIO:
    out = _st(logits=dist_domain(config.num_labels))
    return HeadSignIO(_wave(), out)


# SeqOp: list -> list ====


@HEAD_RULES.register_type(T.AutoModelForCausalLM)
def _causal_lm(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    return HeadSignIO(_text(_tokens(config)), out)


@HEAD_RULES.register_type(T.AutoModelForMaskedLM)
def _masked_lm(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.SPATIAL)
    return HeadSignIO(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(T.AutoModelForTokenClassification)
def _token_cls(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(config.num_labels)), AxisOrdering.SPATIAL)
    return HeadSignIO(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(T.AutoModelForQuestionAnswering)
def _qa(config) -> HeadSignIO:
    f = float_tensor_domain()
    out = seq(_st(start_logits=f, end_logits=f), AxisOrdering.SPATIAL)
    return HeadSignIO(_text(_bitokens(config)), out)


@HEAD_RULES.register_type((T.AutoModelForImageTextToText, T.AutoModelForMultimodalLM))
def _vlm(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    # Layout per model: LLaVA `[C, H, W]`; Qwen-VL / Cosmos flattened patches `[N, C * p * p]` (+ grid).
    ins = _text(
        _tokens(config),
        optional={
            "image_grid_thw": seq(_ints(), length=3),
            "mm_token_type_ids": seq(int_range_domain(0, 2), AxisOrdering.TEMPORAL),
        },
        pixel_values=image_domain() | _vec(),
    )
    return HeadSignIO(ins, out)


@HEAD_RULES.register_type(T.AutoModelForSeq2SeqLM)
def _seq2seq(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    ins = _text(
        _tokens(config),
        decoder_input_ids=_tokens(config),
        optional={"decoder_attention_mask": mask_domain()},
    )
    return HeadSignIO(ins, out)


@HEAD_RULES.register_type(T.AutoModelForSpeechSeq2Seq)
def _speech2text(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    # Whisper `num_mel_bins`, Speech2Text `input_feat_per_channel`.
    n_mels = getattr(config, "num_mel_bins", None) or config.input_feat_per_channel
    spec = spectrogram_domain(n_mels, 16_000)
    ins = dict_domain(
        {"input_features": spec, "decoder_input_ids": _tokens(config)},
        optional={
            "attention_mask": mask_domain(),
            "decoder_attention_mask": mask_domain(),
        },
    )
    return HeadSignIO(ins, out)


@HEAD_RULES.register_type(T.AutoModelForCTC)
def _ctc(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(_vocab(config))), AxisOrdering.TEMPORAL)
    return HeadSignIO(_wave(), out)


@HEAD_RULES.register_type(T.AutoModelForAudioFrameClassification)
def _frame_cls(config) -> HeadSignIO:
    out = seq(_st(logits=dist_domain(config.num_labels)), AxisOrdering.TEMPORAL)
    return HeadSignIO(_wave(), out)


# SetOp: list -> padded set ====


def _det_classes(config) -> int:
    # Softmax DETRs add a no-object class; the rest (focal / sigmoid, e.g. RT-DETR) don't.
    no_object = config.model_type in ("detr", "table-transformer", "yolos")
    return config.num_labels + no_object


@HEAD_RULES.register_type(T.AutoModelForObjectDetection)
def _detection(config) -> HeadSignIO:
    slot = _st(logits=dist_domain(_det_classes(config)), pred_boxes=boxes_domain())
    # Config names vary per model (DETR `num_queries`, YOLOS `num_detection_tokens`).
    q = getattr(config, "num_queries", None) or getattr(
        config, "num_detection_tokens", -1
    )
    out = padded_set_domain(slot, q)
    return HeadSignIO(_pixels(), out)


# PoolOp: more ====


@HEAD_RULES.register_type(T.AutoModelForAudioXVector)
def _xvector(config) -> HeadSignIO:
    # HF quirk: `logits` are `[xvector_output_dim]`, not `[num_labels]`.
    d = config.xvector_output_dim
    out = _st(logits=_vec(d), embeddings=_vec(d))
    return HeadSignIO(_wave(), out)


@HEAD_RULES.register_type(T.AutoModelForMultipleChoice)
def _choice(config) -> HeadSignIO:
    # n candidates per example, `[n, T]`.
    ins = dict_domain(
        {"input_ids": seq(_tokens(config))},
        optional={"attention_mask": seq(mask_domain())},
    )
    return HeadSignIO(ins, _st(logits=_vec()))


@HEAD_RULES.register_type(T.AutoModelForVisualQuestionAnswering)
def _vqa(config) -> HeadSignIO:
    ins = _text(_tokens(config), pixel_values=image_domain())
    return HeadSignIO(ins, _st(logits=_labels(config)))


@HEAD_RULES.register_type(T.AutoModelForZeroShotImageClassification)
def _zero_shot_image(config) -> HeadSignIO:
    # `input_ids` are the n label texts, own batch `[n, T]`, shared by images.
    ins = _text(_tokens(config), pixel_values=image_domain())
    return HeadSignIO(ins, _st(logits_per_image=_vec()))


@HEAD_RULES.register_type(T.AutoModelForPreTraining)
def _pretraining(config) -> HeadSignIO:
    # Mixed list dims (per token, per text): pool, with a nested seq.
    out = _st(
        prediction_logits=seq(dist_domain(_vocab(config)), AxisOrdering.SPATIAL),
        seq_relationship_logits=dist_domain(2),
    )
    return HeadSignIO(_text(_bitokens(config)), out)


# Dense: image -> grid, pool with the grid as the field ====


def _grid() -> Domain:
    return grid_domain(float_tensor_domain())


@HEAD_RULES.register_type(T.AutoModelForDepthEstimation)
def _depth(config) -> HeadSignIO:
    return HeadSignIO(_pixels(), _st(predicted_depth=_grid()))


@HEAD_RULES.register_type(T.AutoModelForNormalEstimation)
def _normals(config) -> HeadSignIO:
    # `[3, H, W]` unit vectors.
    return HeadSignIO(_pixels(), _st(normals=seq(_grid(), length=3)))


@HEAD_RULES.register_type(T.AutoModelForPointmapEstimation)
def _pointmap(config) -> HeadSignIO:
    # `[3, H, W]` XYZ.
    return HeadSignIO(_pixels(), _st(pointmaps=seq(_grid(), length=3)))


@HEAD_RULES.register_type(T.AutoModelForImageMatting)
def _matting(config) -> HeadSignIO:
    # `pixel_values` = RGB + trimap `[4, H, W]`; `alphas` `[1, H, W]`.
    ins = dict_domain({"pixel_values": seq(_grid(), length=4)})
    return HeadSignIO(ins, _st(alphas=seq(_grid(), length=1)))


@HEAD_RULES.register_type(T.AutoModelForSemanticSegmentation)
def _semantic_seg(config) -> HeadSignIO:
    logits = seq(_grid(), AxisOrdering.DISTRIBUTION, config.num_labels)
    return HeadSignIO(_pixels(), _st(logits=logits))


@HEAD_RULES.register_type(T.AutoModelForImageToImage)
def _image_to_image(config) -> HeadSignIO:
    return HeadSignIO(_pixels(), _st(reconstruction=image_domain()))


@HEAD_RULES.register_type(T.AutoModelForMaskedImageModeling)
def _masked_image(config) -> HeadSignIO:
    ins = dict_domain(
        {"pixel_values": image_domain()},
        optional={"bool_masked_pos": mask_domain()},
    )
    return HeadSignIO(ins, _st(reconstruction=image_domain()))


@HEAD_RULES.register_type(T.AutoModelForPoseEstimation)
def _pose(config) -> HeadSignIO:
    # `pixel_values` are person crops (the processor crops boxes); `[K, h, w]` per crop.
    ins = dict_domain(
        {"pixel_values": image_domain()},
        optional={"dataset_index": _ints()},
    )
    return HeadSignIO(ins, _st(heatmaps=seq(_grid(), length=config.num_labels)))


@HEAD_RULES.register_type(T.AutoModelForKeypointMatching)
def _kp_matching(config) -> HeadSignIO:
    # An image pair `[2, C, H, W]` -> per image `[2, K]`, -1 = unmatched.
    out = _st(
        matches=seq(seq(int_range_domain(-1, 2**31 - 1)), length=2),
        matching_scores=seq(seq(float_tensor_domain()), length=2),
    )
    return HeadSignIO(dict_domain({"pixel_values": seq(image_domain(), length=2)}), out)


# SeqOp: more ====


@HEAD_RULES.register_type(T.AutoModelForTextEncoding)
def _text_encoding(config) -> HeadSignIO:
    hidden = _vec(config.get_text_config().hidden_size)
    out = seq(_st(last_hidden_state=hidden), AxisOrdering.SPATIAL)
    return HeadSignIO(_text(_bitokens(config)), out)


@HEAD_RULES.register_type(T.AutoModelForDocumentQuestionAnswering)
def _doc_qa(config) -> HeadSignIO:
    f = float_tensor_domain()
    out = seq(_st(start_logits=f, end_logits=f), AxisOrdering.SPATIAL)
    # LayoutLM: a box per token, `[T, 4]`.
    ins = _text(_bitokens(config), bbox=seq(boxes_domain(), AxisOrdering.SPATIAL))
    return HeadSignIO(ins, out)


@HEAD_RULES.register_type(T.AutoModelForTableQuestionAnswering)
def _table_qa(config) -> HeadSignIO:
    # TAPAS: 7 token types per token (row, column, rank...). `logits_aggregation` dropped (per text).
    types = seq(seq(_ints(), length=7), AxisOrdering.SPATIAL)
    ins = _text(_bitokens(config), token_type_ids=types)
    return HeadSignIO(ins, seq(_st(logits=float_tensor_domain()), AxisOrdering.SPATIAL))


@HEAD_RULES.register_type(
    (T.AutoModelForTextRecognition, T.AutoModelForTableRecognition)
)
def _recognition(config) -> HeadSignIO:
    # ? OCR: an image -> a vector (char logits) per step.
    out = seq(_st(last_hidden_state=_vec()), AxisOrdering.TEMPORAL)
    return HeadSignIO(_pixels(), out)


@HEAD_RULES.register_type(T.AutoModelForAudioTokenization)
def _codec(config) -> HeadSignIO:
    # DAC: `[1, S]` in, `[n_cb, frames]` codes out.
    wave = seq(wave_domain(config.sampling_rate), length=1)
    ids = int_range_domain(0, config.codebook_size - 1)
    codes = seq(seq(ids, AxisOrdering.TEMPORAL), length=config.n_codebooks)
    return HeadSignIO(dict_domain({"input_values": wave}), _st(audio_codes=codes))


@HEAD_RULES.register_type((T.AutoModelForRNNT, T.AutoModelForTDT))
def _transducer(config) -> HeadSignIO:
    # NeMo layout `[frames, bins]`; blank is inside `vocab_size`.
    ins = dict_domain(
        {
            "input_features": seq(_vec(), AxisOrdering.TEMPORAL),
            "decoder_input_ids": _tokens(config),
        },
        optional={"attention_mask": mask_domain()},
    )
    # Joint `[frames, U, V]`; TDT appends duration logits to the vocab ones.
    width = _vocab(config) + len(getattr(config, "durations", ()))
    joint = seq(seq(_vec(width), AxisOrdering.TEMPORAL), AxisOrdering.TEMPORAL)
    return HeadSignIO(ins, _st(logits=joint))


@HEAD_RULES.register_type(T.AutoModelForTextToSpectrogram)
def _text_to_spec(config) -> HeadSignIO:
    # FastSpeech2: `[frames, bins]`.
    spec = seq(_vec(config.num_mel_bins), AxisOrdering.TEMPORAL)
    return HeadSignIO(_text(_tokens(config)), _st(spectrogram=spec))


@HEAD_RULES.register_type(T.AutoModelForTimeSeriesPrediction)
def _forecast(config) -> HeadSignIO:
    f = float_tensor_domain()
    ins = dict_domain(
        {"past_values": seq(f, AxisOrdering.TEMPORAL)},
        optional={"freq": int_range_domain(0, 2)},
    )
    mean = seq(f, AxisOrdering.TEMPORAL, config.horizon_length)
    return HeadSignIO(ins, _st(mean_predictions=mean))


# SetOp: more ====


def _queries(config) -> int:
    return getattr(config, "num_queries", -1)


@HEAD_RULES.register_type(T.AutoModelForImageSegmentation)
def _panoptic(config) -> HeadSignIO:
    slot = _st(
        logits=dist_domain(config.num_labels + 1),
        pred_boxes=boxes_domain(),
        pred_masks=_grid(),
    )
    return HeadSignIO(_pixels(), padded_set_domain(slot, _queries(config)))


@HEAD_RULES.register_type(
    (T.AutoModelForUniversalSegmentation, T.AutoModelForInstanceSegmentation)
)
def _mask_queries(config) -> HeadSignIO:
    # DETR looks different: boxes + masks per query.
    # DETR (softmax) has a no-object class, RF-DETR (sigmoid) not.
    if config.model_type in ("detr", "rf_detr"):
        slot = _st(
            logits=dist_domain(_det_classes(config)),
            pred_boxes=boxes_domain(),
            pred_masks=_grid(),
        )
        return HeadSignIO(_pixels(), padded_set_domain(slot, _queries(config)))

    slot = _st(
        class_queries_logits=dist_domain(config.num_labels + 1),
        masks_queries_logits=_grid(),
    )
    return HeadSignIO(_pixels(), padded_set_domain(slot, _queries(config)))


@HEAD_RULES.register_type(T.AutoModelForKeypointDetection)
def _keypoints(config) -> HeadSignIO:
    slot = _st(
        keypoints=seq(float_tensor_domain(), length=2),
        scores=float_tensor_domain(),
        descriptors=_vec(),
        mask=int_range_domain(0, 1),
    )
    return HeadSignIO(_pixels(), padded_set_domain(slot, config.max_keypoints))


@HEAD_RULES.register_type(T.AutoModelForMaskGeneration)
def _sam(config) -> HeadSignIO:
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
    return HeadSignIO(ins, padded_set_domain(slot))


@HEAD_RULES.register_type(T.AutoModelForZeroShotObjectDetection)
def _zero_shot_det(config) -> HeadSignIO:
    # `input_ids` are n queries per image, `[B * n, T]`; logits `[Q, n]`.
    ins = _text(_tokens(config), pixel_values=image_domain())
    slot = _st(logits=_vec(), pred_boxes=boxes_domain())
    return HeadSignIO(ins, padded_set_domain(slot))


@HEAD_RULES.register_type(T.AutoModelForDecision)
def _decision(config) -> HeadSignIO:
    # Jev: a batch of ONE prompt; per mark (1-indexed token position) a question
    # with `num_options` options scored from the row `offsets[question type]` on.
    # `forward` returns a bare tensor: all options' logits, flat (ragged per question).
    ins = dict_domain(
        {
            "input_ids": _tokens(config),
            "marks": seq(_ints()),
            "num_options": seq(_ints()),
            "question_type_ids": seq(int_range_domain(0, 2)),
        }
    )
    return HeadSignIO(ins, float_tensor_domain())


@HEAD_RULES.register_type(T.AutoModelForTextToWaveform)
def _text_to_wave(config) -> HeadSignIO:
    # VITS-style: tokens -> padded waveform `[S]` (true lengths in `sequence_lengths`).
    # Not bark (no `forward`, only `generate`); omni / musicgen take more inputs.
    sr = getattr(config, "sampling_rate", 16_000)
    ins = _text(_tokens(config), optional={"speaker_id": _ints()})
    return HeadSignIO(ins, _st(waveform=wave_domain(sr)))
