# Copyright (c) AIoWay Authors - All Rights Reserved

"Vision tspecs: grids, images, videos, boxes."

from .items import TensorTSpec
from .seqs import AxisOrdering
from .tspecs import TSpec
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


def grid_tspec(inner: TSpec = TensorTSpec()) -> TSpec:
    "`Spatial[Spatial[inner]]`, `[H, W, ...]`."

    spatial = AxisOrdering.SPATIAL
    return seq(seq(inner, spatial), spatial)


def image_tspec() -> TSpec:
    "`Seq[Spatial[Spatial]]`, `[C, H, W]`."

    return seq(grid_tspec())


def sized_image_tspec(channels: int, height: int, width: int) -> TSpec:
    "An image of this many channels, height and width."

    spatial = AxisOrdering.SPATIAL
    row = seq(tensor_tspec(), spatial, width)
    return seq(seq(row, spatial, height), length=channels)


def video_tspec() -> TSpec:
    "`Temporal[Seq[Spatial[Spatial]]]`, `[T, C, H, W]`."

    return seq(image_tspec(), AxisOrdering.TEMPORAL)


def sized_video_tspec(frames: int, channels: int, height: int, width: int) -> TSpec:
    "A video of this many frames, channels, height and width."

    return seq(
        sized_image_tspec(channels, height, width), AxisOrdering.TEMPORAL, frames
    )


def boxes_tspec() -> TSpec:
    "A box, `[4]`."

    return seq(tensor_tspec(), length=4)


def pixel_mask_tspec() -> TSpec:
    "`Grid[{0, 1}]`, `[H, W]`, 1 = real pixel, 0 = padding. E.g. DETR's `pixel_mask`."

    return grid_tspec(int_range_tspec(0, 1))
