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

from .tspecs import TSpec, InvalidValueForTSpec, KindTSpec, NotNullTSpec
from .extends import Fields, Refine, TypeReq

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

    def check_type(self, obj: torch.Tensor, /) -> None:
        if (family := parse_attr(obj).dtype.family) != self.family:
            raise InvalidValueForTSpec(
                f"dtype family {family}, expected {self.family}"
            )


class GradRefine(Refine):
    "A tensor that requires grad or not."

    requires_grad: bool

    def check_type(self, obj: torch.Tensor, /) -> None:
        if (req := parse_attr(obj).requires_grad) != self.requires_grad:
            raise InvalidValueForTSpec(
                f"requires_grad={req}, expected {self.requires_grad}"
            )


class RangeRefine(Refine):
    "A tensor whose values are in `[low, high]`."

    low: float
    high: float

    def check_data(self, obj: torch.Tensor, /) -> None:
        if not ((obj >= self.low) & (obj <= self.high)).all():
            raise InvalidValueForTSpec(f"values not in [{self.low}, {self.high}]")


class ItemTSpec(KindTSpec[torch.Tensor]):
    "A tensor, one element per example. Any shape: it's all batch."

    def _extends_bases(self) -> cabc.Sequence[TSpec]:
        return [NotNullTSpec()]

    def check_type(self, obj: torch.Tensor, /) -> None:
        if not isinstance(obj, torch.Tensor):
            raise InvalidValueForTSpec(f"Expected a tensor, got {type(obj)=}.")

        super().check_type(obj)


class FieldsTSpec[T](KindTSpec[T]):
    "Shared by struct and dict: these fields, each in its tspec."

    fields: Fields = Fields()

    def check_type(self, obj: T, /) -> None:
        for key, tspec in self.fields.items.items():
            tspec.check_type(self._field(obj, key))

        super().check_type(obj)

    def check_data(self, obj: T, /) -> None:
        for key, tspec in self.fields.items.items():
            tspec.check_data(self._field(obj, key))

        super().check_data(obj)

    def _field(self, obj: T, key: str, /):
        raise NotImplementedError


class TClassTSpec(FieldsTSpec[td.TensorClass]):
    "A tensorclass `cls`, fields fixed by `cls`. Only compares to structs."

    cls: TypeReq = dcls.field(kw_only=True)

    def check_type(self, obj: td.TensorClass, /) -> None:
        if not isinstance(obj, self.cls.cls):
            raise InvalidValueForTSpec(
                f"expected {self.cls.cls.__name__}, got {type(obj).__name__}"
            )

        super().check_type(obj)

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
