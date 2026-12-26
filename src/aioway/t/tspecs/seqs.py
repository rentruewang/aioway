# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The list dims of a tspec: flat, outermost first, `[C, H, W]` for an image.
They are the trailing dims of a tensor, or of the `batch_size` of a tensordict / tensorclass.
"""

import enum

import tensordict as td
import torch

from aioway.t.attrs import ShapeGlob

from .items import float_range_tspec, float_tensor_tspec, int_tensor_tspec, tensor_tspec
from .logics import AndTSpec, NotTSpec, OrTSpec, extract
from .tspecs import TSpec

__all__ = [
    "AxisOrdering",
    "ShapeTSpec",
    "AxesTSpec",
    "seq",
    "sized_tspec",
    "padded_set_tspec",
    "float_list_tspec",
    "float_range_list_tspec",
    "int_list_tspec",
]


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


# Constructors ====


def seq(
    inner: TSpec, ordering: AxisOrdering = AxisOrdering.PLAIN, length: int = -1
) -> TSpec:
    "A list of `inner`: 1 more dim in front of the ones it has."

    parts = inner.tspecs if isinstance(inner, AndTSpec) else (inner,)

    # Right now we don't handle multiple possible shapes for simplcity.
    assert not any(
        isinstance(part, OrTSpec | NotTSpec) for part in parts
    ), f"Use `seq(a) | seq(b)`, not `seq(a | b)`, got {inner}."

    shape = extract(inner, ShapeTSpec)
    axes = extract(inner, AxesTSpec)
    dims = shape.dims if shape is not None else ()
    orderings = axes.orderings if axes is not None else ()

    return AndTSpec(
        (
            *(p for p in parts if not isinstance(p, ShapeTSpec | AxesTSpec)),
            ShapeTSpec((length, *dims)),
            AxesTSpec((ordering, *orderings)),
        )
    )


def sized_tspec(*shape: int, inner: TSpec = tensor_tspec()) -> TSpec:
    "A list of `inner`, `shape` in front of its dims."

    tspec = inner

    for length in reversed(shape):
        tspec = seq(tspec, length=length)

    return tspec


def padded_set_tspec(inner: TSpec, size: int = -1) -> TSpec:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    return seq(inner, length=size)


def float_list_tspec(length: int, *shape: int) -> TSpec:
    "Float examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=float_tensor_tspec())


def float_range_list_tspec(low: float, high: float, length: int, *shape: int) -> TSpec:
    "Float examples of shape `[length, *shape]`, values in `[low, high]`."

    return sized_tspec(length, *shape, inner=float_range_tspec(low, high))


def int_list_tspec(length: int, *shape: int) -> TSpec:
    "Int examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=int_tensor_tspec())
