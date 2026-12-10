# Copyright (c) AIoWay Authors - All Rights Reserved

"Vision domains: grids, images, videos, boxes."

from .core import AxisOrdering, Domain, ItemDomain, SeqDomain
from .utils import int_range_domain, seq, tensor_domain

__all__ = [
    "grid_domain",
    "image_domain",
    "sized_image_domain",
    "video_domain",
    "sized_video_domain",
    "boxes_domain",
    "pixel_mask_domain",
]


def grid_domain(inner: Domain = ItemDomain()) -> SeqDomain:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return seq(seq(inner, spatial), spatial)


def image_domain() -> SeqDomain:
    "`Seq[Spatial[Spatial]]`, `[C, H, W]`."

    return seq(grid_domain())


def sized_image_domain(channels: int, height: int, width: int) -> SeqDomain:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = seq(tensor_domain(), spatial, width)
    return seq(seq(row, spatial, height), length=channels)


def video_domain() -> SeqDomain:
    "`Temporal[Seq[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return seq(image_domain(), AxisOrdering.TEMPORAL)


def sized_video_domain(
    frames: int, channels: int, height: int, width: int
) -> SeqDomain:
    "A video of this many frames, channels, height and width."

    return seq(
        sized_image_domain(channels, height, width), AxisOrdering.TEMPORAL, frames
    )


def boxes_domain() -> SeqDomain:
    "A box, `[4]`."

    return seq(tensor_domain(), length=4)


def pixel_mask_domain() -> SeqDomain:
    "`Grid[{0, 1}]`, `[H, W]`, 1 = real pixel, 0 = padding. E.g. DETR's `pixel_mask`."

    return grid_domain(int_range_domain(0, 1))
