# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The seq family: `inner[length]`, ordered. Only size / ordering / inner, backend agnostic.
A list `ndim` deep is dim `-ndim` of a tensor, or `batch_size[-ndim]` of a tensordict / tensorclass.
"""

import dataclasses as dcls
import enum

import tensordict as td
import torch

from aioway.t.attrs import ShapeGlob

from .logics import extract
from .tspecs import (
    AnyTSpec,
    KindTSpec,
    TSpec,
)

__all__ = ["AxisOrdering", "ListKindTSpec", "SeqTSpec"]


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


class ListKindTSpec(KindTSpec):
    """
    Shared by seq and set: `inner[length]`, one list dim at `-ndim`.
    Checks dim `-ndim`, then `inner` on one element (dim removed, batch kept): recursive from the end.
    """

    inner: TSpec = AnyTSpec()
    "The tspec of each element. `AnyTSpec` = any element."

    length: int = -1
    "`-1` if any."

    @property
    def shape_glob(self) -> ShapeGlob:
        inner = extract(self.inner, KindTSpec)
        inner_dims = inner.shape_glob.dims if inner is not None else ()
        return ShapeGlob((self.length, *inner_dims))

    def is_in(self, obj, /) -> bool:
        if not isinstance(obj, torch.Tensor) and not td.is_tensor_collection(obj):
            return False

        dims = tuple(obj.shape)
        ndim = self.ndim

        if len(dims) < ndim or not self._length_ok(dims[-ndim]):
            return False

        # Homogeneous, so the same over the whole obj.
        return self.inner.is_in(obj) and super().is_in(obj)

    def _length_ok(self, length: int) -> bool:
        return self.length in (-1, length)


class SeqTSpec(ListKindTSpec):
    "Ordered `inner[length]`."

    ordering: AxisOrdering = dcls.field(default=AxisOrdering.PLAIN, kw_only=True)

    def __str__(self) -> str:
        return f"Seq[{self.inner}, {self.ordering.value}, {self.length}]"
