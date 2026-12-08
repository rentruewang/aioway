# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities to build domains. Outside `aioway.ops.domains`, build domains with these."

from collections import abc as cabc

import tensordict as td
import torch

from .collections import DictDomain, TupleDomain
from .core import (
    AxisOrdering,
    TDictDomain,
    Domain,
    DTypeRefine,
    ItemDomain,
    LengthRefine,
    PureDomain,
    RangeRefine,
    Refine,
    Refines,
    SeqDomain,
    SetDomain,
)

__all__ = [
    "Pair",
    "AudioRefine",
    "tensor_domain",
    "float_tensor_domain",
    "int_tensor_domain",
    "int_range_domain",
    "float_range_domain",
    "tdict_domain",
    "dict_domain",
    "tuple_domain",
    "pair_domain",
    "sized_domain",
    "grid_domain",
    "image_domain",
    "sized_image_domain",
    "video_domain",
    "sized_video_domain",
    "wave_domain",
    "spectrogram_domain",
    "tokens_domain",
    "dist_domain",
    "dists_domain",
    "boxes_domain",
    "padded_set_domain",
]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    "What the model sees."

    target: torch.Tensor
    "What the model should predict from `input`."


class AudioRefine(Refine):
    "Audio sampled at `sample_rate` Hz. Different rates are different domains."

    sample_rate: int


# Items ====


def tensor_domain() -> ItemDomain:
    "Any tensor."

    return ItemDomain()


def float_tensor_domain() -> ItemDomain:
    "A float tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="float")))


def int_tensor_domain() -> ItemDomain:
    "An int tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="int")))


def int_range_domain(low: int, high: int) -> ItemDomain:
    "An int tensor, values in `[low, high]`, e.g. a class id."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=low, high=high))
    )


def float_range_domain(low: float, high: float) -> ItemDomain:
    "A float tensor, values in `[low, high]`, e.g. pixels."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="float"), RangeRefine(low=low, high=high))
    )


def tdict_domain(fields: cabc.Mapping[str, PureDomain], /) -> TDictDomain:
    "A tensordict with these fields, other fields allowed."

    return TDictDomain.from_mapping(fields)


def dict_domain(fields: cabc.Mapping[str, PureDomain], /) -> DictDomain:
    "A plain (loose) dict with exactly these keys. Not homogeneous, see `tdict_domain`."

    return DictDomain(frozendict(fields))


def tuple_domain(*domains: PureDomain) -> TupleDomain:
    "A plain (loose) tuple, one domain per item."

    return TupleDomain(domains)


def pair_domain(input: PureDomain, target: PureDomain) -> TDictDomain:
    "A `Pair`'s fields: `input` and `target` in these domains."

    return tdict_domain({"input": input, "target": target})


# Seqs ====


def _seq(
    inner: Domain, ordering: AxisOrdering = AxisOrdering.PLAIN, length: int = -1
) -> SeqDomain:
    refine = Refines.of(LengthRefine(length=length)) if length != -1 else Refines()
    return SeqDomain(inner, ordering=ordering, refine=refine)


def sized_domain(
    *shape: int, inner: ItemDomain = ItemDomain()
) -> SeqDomain | ItemDomain:
    "Nested sized seqs of `shape`, ending with the item `inner`."

    domain: SeqDomain | ItemDomain = inner

    for length in reversed(shape):
        domain = _seq(domain, length=length)

    return domain


def grid_domain(inner: Domain = ItemDomain()) -> SeqDomain:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return _seq(_seq(inner, spatial), spatial)


def image_domain() -> SeqDomain:
    "`Seq[Spatial[Spatial]]`, `[C, H, W]`."

    return _seq(grid_domain())


def sized_image_domain(channels: int, height: int, width: int) -> SeqDomain:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = _seq(tensor_domain(), spatial, width)
    return _seq(_seq(row, spatial, height), length=channels)


def video_domain() -> SeqDomain:
    "`Temporal[Seq[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return _seq(image_domain(), AxisOrdering.TEMPORAL)


def sized_video_domain(
    frames: int, channels: int, height: int, width: int
) -> SeqDomain:
    "A video of this many frames, channels, height and width."

    return _seq(
        sized_image_domain(channels, height, width), AxisOrdering.TEMPORAL, frames
    )


def wave_domain(sample_rate: int) -> SeqDomain:
    "Mono audio sampled at `sample_rate` Hz, `Temporal[float]`, `[S]`."

    return SeqDomain(
        float_tensor_domain(),
        ordering=AxisOrdering.TEMPORAL,
        refine=Refines.of(AudioRefine(sample_rate=sample_rate)),
    )


def spectrogram_domain(bins: int, sample_rate: int) -> SeqDomain:
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. Whisper's log-mel."

    frames = _seq(float_tensor_domain(), AxisOrdering.TEMPORAL)
    return SeqDomain(
        frames,
        ordering=AxisOrdering.SPATIAL,
        refine=Refines.of(
            LengthRefine(length=bins), AudioRefine(sample_rate=sample_rate)
        ),
    )


def tokens_domain(vocab: int) -> SeqDomain:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    return _seq(int_range_domain(0, vocab - 1), AxisOrdering.TEMPORAL)


def dist_domain(size: int) -> SeqDomain:
    "Logits over `size` choices, `[size]`."

    return _seq(float_tensor_domain(), AxisOrdering.DISTRIBUTION, size)


def dists_domain(size: int) -> SeqDomain:
    "`Temporal[dist]`, `[T, size]`, logits per step, e.g. a language model's."

    return _seq(dist_domain(size), AxisOrdering.TEMPORAL)


def boxes_domain() -> SeqDomain:
    "A box, `[4]`."

    return _seq(tensor_domain(), length=4)


def padded_set_domain(inner: Domain, size: int = -1) -> SetDomain:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    refine = Refines.of(LengthRefine(length=size)) if size != -1 else Refines()
    return SetDomain(inner, refine=refine)
