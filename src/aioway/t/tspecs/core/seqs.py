# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The seq family: `inner[length]`, ordered. Only size / ordering / inner, backend agnostic.
A list `ndim` deep is dim `-ndim` of a tensor, or `batch_size[-ndim]` of a tensordict / tensorclass.
"""

import dataclasses as dcls
import enum
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t.attrs import ShapeGlob

from .extends import ABCEnumMeta, Refine, SearchExtends
from .tspecs import (
    AnyTSpec,
    InvalidValueForTSpec,
    KindTSpec,
    TSpec,
)

__all__ = ["AxisOrdering", "LengthRefine", "ListKindTSpec", "SeqTSpec"]


class AxisOrdering(SearchExtends, enum.Enum, metaclass=ABCEnumMeta):
    "What kind of order a list dim has. Batch dims have none."

    PLAIN = "plain"
    "Ordered, nothing more, e.g. channels."

    SPATIAL = "spatial"
    "Locality, e.g. image height / width, frequency bins."

    TEMPORAL = "temporal"
    "Locality and causality, e.g. time."

    DISTRIBUTION = "distribution"
    "Sums to 1."

    def _extends_bases(self) -> cabc.Sequence[AxisOrdering]:
        match self:
            case AxisOrdering.PLAIN:
                return []
            case AxisOrdering.TEMPORAL:
                return [AxisOrdering.SPATIAL]
            case _:
                return [AxisOrdering.PLAIN]


class LengthRefine(Refine):
    "A seq / set of exactly `length` items."

    length: int


class ListKindTSpec(KindTSpec):
    """
    Shared by seq and set: `inner[length]`, one list dim at `-ndim`. Length from `LengthRefine`, else any.
    Checks dim `-ndim`, then `inner` on one element (dim removed, batch kept): recursive from the end.
    """

    inner: TSpec = AnyTSpec()
    "The tspec of each element. `AnyTSpec` = any element."

    @property
    def length(self) -> int:
        "`-1` if any."

        r = self.refine.get(LengthRefine)
        return r.length if isinstance(r, LengthRefine) else -1

    @property
    def shape_glob(self) -> ShapeGlob:
        inner_dims = (
            self.inner.shape_glob.dims if isinstance(self.inner, KindTSpec) else ()
        )
        return ShapeGlob((self.length, *inner_dims))

    def _peel(self) -> KindTSpec | None:
        return self.inner if isinstance(self.inner, KindTSpec) else None

    def check_type(self, obj, /) -> None:
        if not isinstance(obj, torch.Tensor) and not td.is_tensor_collection(obj):
            raise InvalidValueForTSpec(
                f"expected a tensor or tensordict, got {type(obj)=}"
            )

        dims = tuple(obj.shape)
        ndim = self.ndim

        if len(dims) < ndim:
            raise InvalidValueForTSpec(f"needs {ndim} dims, got {dims}")

        self._check_length(dims[-ndim])

        # Homogeneous, so the same over the whole obj.
        self.inner.check_type(obj)
        super().check_type(obj)

    def check_data(self, obj, /) -> None:
        # Values don't change when a dim is peeled.
        self.inner.check_data(obj)
        super().check_data(obj)

    def _check_length(self, length: int) -> None:
        if self.length != -1 and length != self.length:
            raise InvalidValueForTSpec(f"length {length}, expected {self.length}")


class SeqTSpec(ListKindTSpec):
    "Ordered `inner[length]`."

    ordering: AxisOrdering = dcls.field(default=AxisOrdering.PLAIN, kw_only=True)

    def __str__(self) -> str:
        return f"Seq[{self.inner}, {self.ordering.value}, {self.length}]"
