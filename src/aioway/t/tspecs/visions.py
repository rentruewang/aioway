# Copyright (c) AIoWay Authors - All Rights Reserved

"Vision tspecs: grids, images, videos, boxes."

from .core import AxisOrdering, TSpec, ItemTSpec, SeqTSpec
from .utils import int_range_tspec, seq, tensor_tspec

__all__ = [
    "grid_tspec",
    "image_tspec",
    "sized_image_tspec",
    "video_tspec",
    "sized_video_tspec",
    "boxes_tspec",
    "pixel_mask_tspec",
]


def grid_tspec(inner: TSpec = ItemTSpec()) -> SeqTSpec:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return seq(seq(inner, spatial), spatial)


def image_tspec() -> SeqTSpec:
    "`Seq[Spatial[Spatial]]`, `[C, H, W]`."

    return seq(grid_tspec())


def sized_image_tspec(channels: int, height: int, width: int) -> SeqTSpec:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = seq(tensor_tspec(), spatial, width)
    return seq(seq(row, spatial, height), length=channels)


def video_tspec() -> SeqTSpec:
    "`Temporal[Seq[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return seq(image_tspec(), AxisOrdering.TEMPORAL)


def sized_video_tspec(
    frames: int, channels: int, height: int, width: int
) -> SeqTSpec:
    "A video of this many frames, channels, height and width."

    return seq(
        sized_image_tspec(channels, height, width), AxisOrdering.TEMPORAL, frames
    )


def boxes_tspec() -> SeqTSpec:
    "A box, `[4]`."

    return seq(tensor_tspec(), length=4)


def pixel_mask_tspec() -> SeqTSpec:
    "`Grid[{0, 1}]`, `[H, W]`, 1 = real pixel, 0 = padding. E.g. DETR's `pixel_mask`."

    return grid_tspec(int_range_tspec(0, 1))
