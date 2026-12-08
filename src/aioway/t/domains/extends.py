# Copyright (c) AIoWay Authors - All Rights Reserved

"""
`Extends`: the base of every covariantly compared domain field. Only `is_sub`.
Either search (`SearchExtends`, walk `_extends_bases()`) or override `is_sub` directly (e.g. `TypeWrap`).
"""

import abc
import dataclasses as dcls
import enum
import typing
from collections import abc as cabc

__all__ = ["ABCEnumMeta", "Extends", "Refine", "SearchExtends", "TypeWrap"]


class Extends:
    "Covariant comparison: `is_sub` only. Subclass `SearchExtends`, or override `is_sub`."

    def is_sub(self, other: typing.Any, /) -> bool:
        "If `self` is under `other` (or equal)."

        raise NotImplementedError


class SearchExtends(Extends, metaclass=abc.ABCMeta):
    "Under `other` if equal, or one of `_extends_bases()` is (fan-out search)."

    @abc.abstractmethod
    def _extends_bases(self) -> cabc.Sequence[Extends]:
        "The immediate bases that this extends."

        raise NotImplementedError

    def is_sub(self, other: typing.Any, /) -> bool:
        return self == other or any(
            base.is_sub(other) for base in self._extends_bases()
        )


class ABCEnumMeta(abc.ABCMeta, enum.EnumType):
    "Metaclass for enums subclassing `SearchExtends` (avoids the metaclass conflict)."


@dcls.dataclass(frozen=True)
class TypeWrap(Extends):
    "A Python class as a domain field: under = `issubclass`."

    cls: type

    def is_sub(self, other: typing.Any, /) -> bool:
        return isinstance(other, TypeWrap) and issubclass(self.cls, other.cls)


_SIMPLE = (bool, int, float, str, enum.Enum)
"The only value types a `Refine` field may hold."


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
class _RefineDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True, kw_only=True)(cls)


class Refine(Extends, _RefineDclsMixin):
    """
    Value facts that narrow a domain, e.g. `AudioRefine(sample_rate=16000)`, a dtype, a range.
    This is the value part of a dependent type (which `Domain`s are).

    Named after refinement types (`{x: T | P(x)}`: a base type plus a predicate on its values),
    as the domain is the base type and this is the predicate. Alternatives rejected:
    `Meta` (vague), `Param` (clashes with torch `nn.Parameter`), `Tag` / `Label` (read as
    descriptive, ignored by compare), `Ref` (reads as reference), `Index` (jargon).

    Subclasses become frozen, kw-only dataclasses automatically.
    Fields hold simple values only (`bool`, `int`, `float`, `str`, enums).
    Compared by value: `is_sub` is `==`.
    """

    def __post_init__(self) -> None:
        for key, val in vars(self).items():
            if not isinstance(val, _SIMPLE):
                raise TypeError(
                    f"Refine field {key!r} must be a simple type, got {type(val)=}."
                )

    def is_sub(self, other: typing.Any, /) -> bool:
        return self == other

    def check_type(self, obj: typing.Any, /) -> None:
        "Checks on metadata (dtype, shape), safe on fake tensors."

    def check_data(self, obj: typing.Any, /) -> None:
        "Checks on real values (e.g. range)."
