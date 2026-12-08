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
from aioway.t.cols import TDictList

from .domains import (
    AnyDomain,
    Domain,
    InvalidValueForDomain,
    KindDomain,
)
from .extends import ABCEnumMeta, Refine, SearchExtends

__all__ = ["AxisOrdering", "LengthRefine", "ListKindDomain", "SeqDomain"]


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


class ListKindDomain(KindDomain):
    """
    Shared by seq and set: `inner[length]`, one list dim at `-ndim`. Length from `LengthRefine`, else any.
    Checks dim `-ndim`, then `inner` on one element (dim removed, batch kept): recursive from the end.
    """

    inner: Domain = AnyDomain()
    "The domain of each element. `AnyDomain` = any element."

    @property
    def length(self) -> int:
        "`-1` if any."

        r = self.refine.get(LengthRefine)
        return r.length if isinstance(r, LengthRefine) else -1

    @property
    def shape_glob(self) -> ShapeGlob:
        inner_dims = (
            self.inner.shape_glob.dims if isinstance(self.inner, KindDomain) else ()
        )
        return ShapeGlob((self.length, *inner_dims))

    def _peel(self) -> KindDomain | None:
        return self.inner if isinstance(self.inner, KindDomain) else None

    def check_type(self, obj, /) -> None:
        dims = _dims_of(obj)
        ndim = self.ndim

        if len(dims) < ndim:
            raise InvalidValueForDomain(f"needs {ndim} dims, got {dims}")

        self._check_length(dims[-ndim])

        if dims[-ndim]:
            self.inner.check_type(obj[(..., 0, *[slice(None)] * (ndim - 1))])

        super().check_type(obj)

    def check_data(self, obj, /) -> None:
        # Values don't change when a dim is peeled.
        self.inner.check_data(obj)
        super().check_data(obj)

    def _check_length(self, length: int) -> None:
        if self.length != -1 and length != self.length:
            raise InvalidValueForDomain(f"length {length}, expected {self.length}")


class SeqDomain(ListKindDomain):
    "Ordered `inner[length]`. `Seq[Any]` also takes a ragged `TDictList`."

    ordering: AxisOrdering = dcls.field(default=AxisOrdering.PLAIN, kw_only=True)

    def __str__(self) -> str:
        return f"Seq[{self.inner}, {self.ordering.value}, {self.length}]"

    def check_type(self, obj, /) -> None:
        if not isinstance(obj, TDictList):
            return super().check_type(obj)

        if not isinstance(self.inner, AnyDomain):
            raise InvalidValueForDomain(f"a TDictList is only Seq[Any], not {self}")

        self._check_length(len(obj))

    def check_data(self, obj, /) -> None:
        if not isinstance(obj, TDictList):
            super().check_data(obj)


def _dims_of(obj) -> tuple[int, ...]:
    if isinstance(obj, torch.Tensor):
        return tuple(obj.shape)

    if td.is_tensor_collection(obj):
        return tuple(obj.batch_size)

    raise InvalidValueForDomain(f"expected a tensor or tensordict, got {type(obj)=}")
