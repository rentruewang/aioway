# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities to build tensor domains."

from .tensors import (
    AxisOrdering,
    IntRangeItemDomain,
    ScoreTensorDomain,
    SizedListDomain,
    SizedTensorDomain,
    SpectrogramDomain,
    TensorItemDomain,
    TensorListDomain,
    WaveDomain,
)

__all__ = [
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


def sized_of(*shape: int) -> SizedTensorDomain:
    "Nested sized lists of `shape`, ending with an item."

    domain: SizedTensorDomain = TensorItemDomain()

    for length in reversed(shape):
        domain = SizedListDomain(domain, length=length)

    return domain


def grid_of(inner: SizedTensorDomain = TensorItemDomain()) -> TensorListDomain:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return TensorListDomain(TensorListDomain(inner, spatial), spatial)


def image() -> TensorListDomain:
    "`List[Spatial[Spatial]]`, `[C, H, W]`."

    return TensorListDomain(grid_of())


def sized_image(channels: int, height: int, width: int) -> SizedListDomain:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = SizedListDomain(ordering=spatial, length=width)
    grid = SizedListDomain(row, spatial, length=height)
    return SizedListDomain(grid, length=channels)


def video() -> TensorListDomain:
    "`Temporal[List[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return TensorListDomain(image(), AxisOrdering.TEMPORAL)


def sized_video(frames: int, channels: int, height: int, width: int) -> SizedListDomain:
    "A video of this many frames, channels, height and width."

    image = sized_image(channels, height, width)
    return SizedListDomain(image, AxisOrdering.TEMPORAL, length=frames)


def wave(sample_rate: int) -> WaveDomain:
    "Mono audio sampled at `sample_rate` Hz, `[S]`."

    return WaveDomain(sample_rate=sample_rate)


def spectrogram(bins: int, sample_rate: int) -> SpectrogramDomain:
    "Real spectrogram, `[bins, frames]`, e.g. Whisper's log-mel `input_features`."

    return SpectrogramDomain(length=bins, sample_rate=sample_rate)


def tokens(vocab: int) -> TensorListDomain:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    token = IntRangeItemDomain(low=0, high=vocab - 1)
    return TensorListDomain(token, AxisOrdering.TEMPORAL)


def dist(size: int) -> SizedListDomain:
    "Logits over `size` choices, `[size]`."

    return SizedListDomain(ScoreTensorDomain(), AxisOrdering.DISTRIBUTION, length=size)


def dists(size: int) -> TensorListDomain:
    "`Temporal[dist]`, `[T, size]`, logits per step, e.g. a language model's."

    return TensorListDomain(dist(size), AxisOrdering.TEMPORAL)


def boxes() -> SizedListDomain:
    "A box, `[4]`."

    return SizedListDomain(length=4)


def padded_set(inner: SizedTensorDomain, size: int = -1) -> SizedListDomain:
    """
    An unordered list padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    return SizedListDomain(inner, AxisOrdering.RANDOM, length=size)
