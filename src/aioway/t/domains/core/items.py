# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The item kind: one element per example, no list dims.
`ItemDomain` (a tensor, the primitive), `StructDomain` (a tensorclass), `DictDomain` (a tensordict).
Any leading dims of an item are batch.
"""

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t._utils import tcol_to_tdict
from aioway.t.attrs import DTypeFamily, parse_attr

from .domains import (
    InvalidValueForDomain,
    KindDomain,
    PureDomain,
)
from .extends import Fields, Refine, TypeWrap

__all__ = [
    "DTypeRefine",
    "GradRefine",
    "RangeRefine",
    "ItemDomain",
    "FieldsDomain",
    "StructDomain",
    "DictDomain",
]


class DTypeRefine(Refine):
    "A tensor of this dtype family."

    family: DTypeFamily

    def check_type(self, obj: torch.Tensor, /) -> None:
        if (family := parse_attr(obj).dtype.family) != self.family:
            raise InvalidValueForDomain(
                f"dtype family {family}, expected {self.family}"
            )


class GradRefine(Refine):
    "A tensor that requires grad or not."

    requires_grad: bool

    def check_type(self, obj: torch.Tensor, /) -> None:
        if (req := parse_attr(obj).requires_grad) != self.requires_grad:
            raise InvalidValueForDomain(
                f"requires_grad={req}, expected {self.requires_grad}"
            )


class RangeRefine(Refine):
    "A tensor whose values are in `[low, high]`."

    low: float
    high: float

    def check_data(self, obj: torch.Tensor, /) -> None:
        if not ((obj >= self.low) & (obj <= self.high)).all():
            raise InvalidValueForDomain(f"values not in [{self.low}, {self.high}]")


class ItemDomain(KindDomain[torch.Tensor]):
    "A tensor, one element per example. Any shape: it's all batch."

    def _extends_bases(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    def check_type(self, obj: torch.Tensor, /) -> None:
        if not isinstance(obj, torch.Tensor):
            raise InvalidValueForDomain(f"Expected a tensor, got {type(obj)=}.")

        super().check_type(obj)


class FieldsDomain[T](KindDomain[T]):
    "Shared by struct and dict: these fields, each in its domain."

    fields: Fields = Fields()

    def check_type(self, obj: T, /) -> None:
        for key, domain in self.fields.items.items():
            domain.check_type(self._field(obj, key))

        super().check_type(obj)

    def check_data(self, obj: T, /) -> None:
        for key, domain in self.fields.items.items():
            domain.check_data(self._field(obj, key))

        super().check_data(obj)

    def _field(self, obj: T, key: str, /):
        raise NotImplementedError


class StructDomain(FieldsDomain[td.TensorClass]):
    "A tensorclass `cls`, fields fixed by `cls`. Only compares to structs."

    cls: TypeWrap = dcls.field(kw_only=True)

    def check_type(self, obj: td.TensorClass, /) -> None:
        if not isinstance(obj, self.cls.cls):
            raise InvalidValueForDomain(
                f"expected {self.cls.cls.__name__}, got {type(obj).__name__}"
            )

        super().check_type(obj)

    def _field(self, obj: td.TensorClass, key: str, /):
        return getattr(obj, key)


class DictDomain(FieldsDomain[td.TensorDictBase]):
    "A tensordict, other fields allowed (`void*`). Only compares to dicts."

    @classmethod
    def from_mapping(cls, fields: cabc.Mapping[str, PureDomain], /) -> typing.Self:
        return cls(Fields(frozendict(fields)))

    def _field(self, obj: td.TensorDictBase, key: str, /):
        try:
            obj = tcol_to_tdict(obj)
        except ValueError:
            raise InvalidValueForDomain("Not a tensor collection.")

        if key not in obj.keys():
            raise InvalidValueForDomain(f"missing key {key!r}")

        return obj[key]
