# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities to build tensor domains."

from .domains import AnyDomain, Domain
from .tensors import (
    AxisOrdering,
    SizedListDomain,
    SizedMixin,
    TensorItemDomain,
    TensorListDomain,
)

__all__ = [
    "sized_of",
    "grid_of",
    "image",
    "sized_image",
    "video",
    "sized_video",
]


def sized_of(*shape: int) -> SizedMixin:
    "Nested sized lists of `shape`, ending with an item."

    domain: SizedMixin = TensorItemDomain()

    for length in reversed(shape):
        domain = SizedListDomain(domain, length=length)

    return domain


def grid_of(inner: Domain = AnyDomain()) -> TensorListDomain:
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


def sized_video(
    frames: int, channels: int, height: int, width: int
) -> SizedListDomain:
    "A video of this many frames, channels, height and width."

    image = sized_image(channels, height, width)
    return SizedListDomain(image, AxisOrdering.TEMPORAL, length=frames)
