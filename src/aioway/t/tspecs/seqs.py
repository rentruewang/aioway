# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The list dims of a tspec: flat, outermost first, `[C, H, W]` for an image.
They are the trailing dims of a tensor, or of the `batch_size` of a tensordict / tensorclass.
"""

import enum

import tensordict as td
import torch

from aioway.t.attrs import ShapeGlob

from .tspecs import TSpec

__all__ = ["AxisOrdering", "ShapeTSpec", "AxesTSpec"]


class AxisOrdering(enum.Enum):
    "What kind of order a list dim has. Batch dims have none."

    PLAIN = "plain"
    "Ordered, nothing more, e.g. channels."

    SPATIAL = "spatial"
    "Locality, e.g. image height / width, frequency bins."

    TEMPORAL = "temporal"
    "Locality and causality, e.g. time."

    DISTRIBUTION = "distribution"
    "Sums to 1."


class ShapeTSpec(TSpec):
    "The trailing dims are `dims`, `-1` if any length. Dims in front are batch."

    dims: tuple[int, ...]

    def is_in(self, obj, /) -> bool:
        if not isinstance(obj, torch.Tensor) and not td.is_tensor_collection(obj):
            return False

        return tuple(obj.shape) in ShapeGlob((..., *self.dims))


class AxesTSpec(TSpec):
    "The ordering of each list dim."

    orderings: tuple[AxisOrdering, ...]

    def is_in(self, obj, /) -> bool:
        # The value can't show it.
        return True
