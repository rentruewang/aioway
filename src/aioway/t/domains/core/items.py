# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The item family: one element per example, no list dims.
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

from .domains import InvalidValueForDomain, KindDomain, PureDomain

__all__ = [
    "ItemDomain",
    "CoreDTypeFamilyMixin",
    "CoreRequiresGradMixin",
    "CoreRangeMixin",
    "CoreIntItemDomain",
    "FloatItemDomain",
    "CoreIntRangeItemDomain",
    "FieldsDomain",
    "StructDomain",
    "DictDomain",
]


# Tensors ====


class ItemDomain(KindDomain[torch.Tensor]):
    "A tensor, one element per example. Any shape: it's all batch."

    kind: typing.ClassVar[str] = "item"

    def _extends_bases(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    def check_type(self, obj: torch.Tensor, /) -> None:
        if not isinstance(obj, torch.Tensor):
            raise InvalidValueForDomain(f"Expected a tensor, got {type(obj)=}.")


class CoreDTypeFamilyMixin(ItemDomain):
    "A tensor of this dtype family."

    family: DTypeFamily = dcls.field(kw_only=True)

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        if (family := parse_attr(obj).dtype.family) != self.family:
            raise InvalidValueForDomain(
                f"dtype family {family}, expected {self.family}"
            )


class CoreRequiresGradMixin(ItemDomain):
    "A tensor that requires grad or not."

    requires_grad: bool = dcls.field(kw_only=True)

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        if (req_grad := parse_attr(obj).requires_grad) != self.requires_grad:
            raise InvalidValueForDomain(f"{req_grad=}, expected {self.requires_grad}")


class CoreRangeMixin(ItemDomain):
    "A tensor whose values are in `[low, high]`."

    low: float = dcls.field(kw_only=True)
    high: float = dcls.field(kw_only=True)

    def check_data(self, obj: torch.Tensor, /) -> None:
        super().check_data(obj)

        if not ((obj >= self.low) & (obj <= self.high)).all():
            raise InvalidValueForDomain(f"values not in [{self.low}, {self.high}]")


class CoreIntItemDomain(CoreDTypeFamilyMixin):
    "An int tensor. Dup of `tensors.IntItemDomain` (to be removed)."

    family: DTypeFamily = dcls.field(default="int", init=False)

    def _extends_bases(self) -> cabc.Sequence[PureDomain]:
        return [ItemDomain()]


class FloatItemDomain(CoreDTypeFamilyMixin):
    "A float tensor. Was `FloatTensorDomain` / `ScoreTensorDomain`."

    family: DTypeFamily = dcls.field(default="float", init=False)

    def _extends_bases(self) -> cabc.Sequence[PureDomain]:
        return [ItemDomain()]


class CoreIntRangeItemDomain(CoreRangeMixin, CoreIntItemDomain):
    "An int tensor, values in `[low, high]`, e.g. a class id."

    def _extends_bases(self) -> cabc.Sequence[PureDomain]:
        return [CoreIntItemDomain()]


# Structs / dicts ====


class FieldsDomain[T](KindDomain[T]):
    "Shared by struct and dict: these fields, each in its domain."

    kind: typing.ClassVar[str] = "item"

    fields: frozendict[str, PureDomain] = frozendict()

    def check_type(self, obj: T, /) -> None:
        for key, domain in self.fields.items():
            domain.check_type(self._field(obj, key))

    def check_data(self, obj: T, /) -> None:
        for key, domain in self.fields.items():
            domain.check_data(self._field(obj, key))

    def _field(self, obj: T, key: str, /):
        raise NotImplementedError


class StructDomain(FieldsDomain[td.TensorClass]):
    "A tensorclass `cls`. Fields are fixed by `cls`."

    cls: type[td.TensorClass] = dcls.field(kw_only=True)

    def check_type(self, obj: td.TensorClass, /) -> None:
        if not isinstance(obj, self.cls):
            raise InvalidValueForDomain(
                f"expected {self.cls.__name__}, got {type(obj).__name__}"
            )

        super().check_type(obj)

    def _field(self, obj: td.TensorClass, key: str, /):
        return getattr(obj, key)

    def _is_sub_same_family(self, domain: KindDomain, /) -> bool:
        match domain:
            case StructDomain():
                return self.cls is domain.cls and _fields_sub(
                    self.fields, domain.fields
                )
            case DictDomain():
                return _fields_sub(self.fields, domain.fields)
            case _:
                return False


class DictDomain(FieldsDomain[td.TensorDictBase]):
    "A tensordict, other fields allowed (`void*`)."

    @classmethod
    def from_mapping(cls, fields: cabc.Mapping[str, PureDomain], /) -> typing.Self:
        return cls(frozendict(fields))

    def _field(self, obj: td.TensorDictBase, key: str, /):
        obj = _to_tdict(obj)

        if key not in obj.keys():
            raise InvalidValueForDomain(f"missing key {key!r}")

        return obj[key]

    def _is_sub_same_family(self, domain: KindDomain, /) -> bool:
        # More fields <= fewer. Never <= a struct (open vs fixed).
        return isinstance(domain, DictDomain) and _fields_sub(
            self.fields, domain.fields
        )


def _fields_sub(
    ours: cabc.Mapping[str, PureDomain], theirs: cabc.Mapping[str, PureDomain]
) -> bool:
    "Every field of `theirs` is in `ours`, as a sub domain."

    return all(key in ours and ours[key].is_sub(dom) for key, dom in theirs.items())


def _to_tdict(obj) -> td.TensorDictBase:
    try:
        return tcol_to_tdict(obj)
    except ValueError:
        raise InvalidValueForDomain("Not a tensor collection.")
