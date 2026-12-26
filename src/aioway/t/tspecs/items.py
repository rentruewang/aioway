# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The item kind: one element per example, no list dims.
`TensorTSpec` (a tensor, the primitive), `TClassTSpec` (a tensorclass), `TDictTSpec` (a tensordict).
Any leading dims of an item are batch.
"""

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t._utils import tcol_to_tdict
from aioway.t.attrs import DTypeFamily, parse_attr

from .tspecs import InvalidValueForTSpec, TSpec

__all__ = [
    "Fields",
    "TypeReq",
    "DTypeTSpec",
    "GradTSpec",
    "LowerTSpec",
    "UpperTSpec",
    "TensorTSpec",
    "FieldsTSpec",
    "TClassTSpec",
    "TDictTSpec",
]


@dcls.dataclass(frozen=True)
class TypeReq:
    "A Python class as a tspec field."

    cls: type


@dcls.dataclass(frozen=True)
class Fields:
    """
    Named fields, each a `TSpec`.

    This is needed because some types do not know the fields statically.
    """

    items: frozendict[str, typing.Any] = frozendict()


class DTypeTSpec(TSpec[torch.Tensor]):
    "A tensor of this dtype family."

    family: DTypeFamily

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return (
            isinstance(obj, torch.Tensor)
            and parse_attr(obj).dtype.family == self.family
        )


class GradTSpec(TSpec[torch.Tensor]):
    "A tensor that requires grad or not."

    requires_grad: bool

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return (
            isinstance(obj, torch.Tensor)
            and parse_attr(obj).requires_grad == self.requires_grad
        )


class LowerTSpec(TSpec[torch.Tensor]):
    "A tensor whose values are `>= low`."

    low: float

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return isinstance(obj, torch.Tensor) and bool((obj >= self.low).all())


class UpperTSpec(TSpec[torch.Tensor]):
    "A tensor whose values are `<= high`."

    high: float

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return isinstance(obj, torch.Tensor) and bool((obj <= self.high).all())


class TensorTSpec(TSpec[torch.Tensor]):
    "A tensor. Any shape: it's all batch."

    def is_in(self, obj: torch.Tensor, /) -> bool:
        return isinstance(obj, torch.Tensor)


class FieldsTSpec[T](TSpec[T]):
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
