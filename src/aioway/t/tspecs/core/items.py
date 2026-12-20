# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The item kind: one element per example, no list dims.
`ItemTSpec` (a tensor, the primitive), `TClassTSpec` (a tensorclass), `TDictTSpec` (a tensordict).
Any leading dims of an item are batch.
"""

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t._utils import tcol_to_tdict
from aioway.t.attrs import DTypeFamily, parse_attr

from .extends import Fields, Refine, TypeReq
from .tspecs import InvalidValueForTSpec, KindTSpec, NotNullTSpec, TSpec

__all__ = [
    "DTypeRefine",
    "GradRefine",
    "RangeRefine",
    "ItemTSpec",
    "FieldsTSpec",
    "TClassTSpec",
    "TDictTSpec",
]


class DTypeRefine(Refine):
    "A tensor of this dtype family."

    family: DTypeFamily

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return parse_attr(obj).dtype.family == self.family


class GradRefine(Refine):
    "A tensor that requires grad or not."

    requires_grad: bool

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return parse_attr(obj).requires_grad == self.requires_grad


class RangeRefine(Refine):
    "A tensor whose values are in `[low, high]`."

    low: float
    high: float

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return bool(((obj >= self.low) & (obj <= self.high)).all())


class ItemTSpec(KindTSpec[torch.Tensor]):
    "A tensor, one element per example. Any shape: it's all batch."

    def _extends_bases(self) -> cabc.Sequence[TSpec]:
        return [NotNullTSpec()]

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return isinstance(obj, torch.Tensor) and super().is_in(obj)


class FieldsTSpec[T](KindTSpec[T]):
    "Shared by struct and dict: these fields, each in its tspec."

    fields: Fields = Fields()

    def is_in(self, obj: T, /) -> bool:
        try:
            fields = {key: self._field(obj, key) for key in self.fields.items}
        except InvalidValueForTSpec:
            return False

        return all(
            tspec.is_in(fields[key]) for key, tspec in self.fields.items.items()
        ) and super().is_in(obj)

    def _field(self, obj: T, key: str, /):
        raise NotImplementedError


class TClassTSpec(FieldsTSpec[td.TensorClass]):
    "A tensorclass `cls`, fields fixed by `cls`. Only compares to structs."

    cls: TypeReq = dcls.field(kw_only=True)

    def is_in(self, obj: td.TensorClass, /) -> bool:
        return isinstance(obj, self.cls.cls) and super().is_in(obj)

    def _field(self, obj: td.TensorClass, key: str, /):
        return getattr(obj, key)


class TDictTSpec(FieldsTSpec[td.TensorDictBase]):
    "A tensordict, other fields allowed (`void*`). Only compares to dicts."

    @classmethod
    def from_mapping(cls, fields: cabc.Mapping[str, TSpec], /) -> typing.Self:
        return cls(Fields(frozendict(fields)))

    def _field(self, obj: td.TensorDictBase, key: str, /):
        try:
            obj = tcol_to_tdict(obj)
        except ValueError:
            raise InvalidValueForTSpec("Not a tensor collection.")

        if key not in obj.keys():
            raise InvalidValueForTSpec(f"missing key {key!r}")

        return obj[key]
