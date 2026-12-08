# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities to build domains. Outside `aioway.t.domains`, build domains with these."

from collections import abc as cabc

import tensordict as td
import torch

from .core import (
    AxisOrdering,
    DictDomain,
    Domain,
    DTypeRefine,
    Fields,
    ItemDomain,
    LengthRefine,
    PureDomain,
    RangeRefine,
    Refine,
    Refines,
    SeqDomain,
    SetDomain,
    StructDomain,
    TypeWrap,
)

__all__ = [
    "Pair",
    "AudioRefine",
    "tensor",
    "float_tensor",
    "int_tensor",
    "int_range",
    "float_range",
    "dict_of",
    "pair_of",
    "sized_of",
    "grid_of",
    "image",
    "sized_image",
    "video",
    "sized_video",
    "wave",
    "spectrogram",
    "tokens",
    "dist",
    "dists",
    "boxes",
    "padded_set",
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


def tensor() -> ItemDomain:
    "Any tensor."

    return ItemDomain()


def float_tensor() -> ItemDomain:
    "A float tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="float")))


def int_tensor() -> ItemDomain:
    "An int tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="int")))


def int_range(low: int, high: int) -> ItemDomain:
    "An int tensor, values in `[low, high]`, e.g. a class id."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=low, high=high))
    )


def float_range(low: float, high: float) -> ItemDomain:
    "A float tensor, values in `[low, high]`, e.g. pixels."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="float"), RangeRefine(low=low, high=high))
    )


def dict_of(fields: cabc.Mapping[str, PureDomain], /) -> DictDomain:
    "A tensordict with these fields, other fields allowed."

    return DictDomain.from_mapping(fields)


def pair_of(input: Domain, target: Domain) -> StructDomain:
    "A `Pair` whose `input` and `target` are in these domains."

    return StructDomain(
        Fields(frozendict(input=input, target=target)), cls=TypeWrap(Pair)
    )


# Seqs ====


def _seq(
    inner: Domain, ordering: AxisOrdering = AxisOrdering.PLAIN, length: int = -1
) -> SeqDomain:
    refine = Refines.of(LengthRefine(length=length)) if length != -1 else Refines()
    return SeqDomain(inner, ordering=ordering, refine=refine)


def sized_of(*shape: int, inner: ItemDomain = ItemDomain()) -> SeqDomain | ItemDomain:
    "Nested sized seqs of `shape`, ending with the item `inner`."

    domain: SeqDomain | ItemDomain = inner

    for length in reversed(shape):
        domain = _seq(domain, length=length)

    return domain


def grid_of(inner: Domain = ItemDomain()) -> SeqDomain:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return _seq(_seq(inner, spatial), spatial)


def image() -> SeqDomain:
    "`Seq[Spatial[Spatial]]`, `[C, H, W]`."

    return _seq(grid_of())


def sized_image(channels: int, height: int, width: int) -> SeqDomain:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = _seq(tensor(), spatial, width)
    return _seq(_seq(row, spatial, height), length=channels)


def video() -> SeqDomain:
    "`Temporal[Seq[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return _seq(image(), AxisOrdering.TEMPORAL)


def sized_video(frames: int, channels: int, height: int, width: int) -> SeqDomain:
    "A video of this many frames, channels, height and width."

    return _seq(
        sized_image(channels, height, width), AxisOrdering.TEMPORAL, frames
    )


def wave(sample_rate: int) -> SeqDomain:
    "Mono audio sampled at `sample_rate` Hz, `Temporal[float]`, `[S]`."

    return SeqDomain(
        float_tensor(),
        ordering=AxisOrdering.TEMPORAL,
        refine=Refines.of(AudioRefine(sample_rate=sample_rate)),
    )


def spectrogram(bins: int, sample_rate: int) -> SeqDomain:
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. Whisper's log-mel."

    frames = _seq(float_tensor(), AxisOrdering.TEMPORAL)
    return SeqDomain(
        frames,
        ordering=AxisOrdering.SPATIAL,
        refine=Refines.of(
            LengthRefine(length=bins), AudioRefine(sample_rate=sample_rate)
        ),
    )


def tokens(vocab: int) -> SeqDomain:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    return _seq(int_range(0, vocab - 1), AxisOrdering.TEMPORAL)


def dist(size: int) -> SeqDomain:
    "Logits over `size` choices, `[size]`."

    return _seq(float_tensor(), AxisOrdering.DISTRIBUTION, size)


def dists(size: int) -> SeqDomain:
    "`Temporal[dist]`, `[T, size]`, logits per step, e.g. a language model's."

    return _seq(dist(size), AxisOrdering.TEMPORAL)


def boxes() -> SeqDomain:
    "A box, `[4]`."

    return _seq(tensor(), length=4)


def padded_set(inner: Domain, size: int = -1) -> SetDomain:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    refine = Refines.of(LengthRefine(length=size)) if size != -1 else Refines()
    return SetDomain(inner, refine=refine)
