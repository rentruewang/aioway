# Copyright (c) AIoWay Authors - All Rights Reserved

"""
`Extends`: the base of every covariantly compared domain field. Only `is_sub`.
`is_sub` = `==` or the strict `_is_sub`; subclasses override `_is_sub` only (search: `SearchExtends`, direct: `TypeWrap`).
"""

import abc
import dataclasses as dcls
import enum
import typing
from collections import abc as cabc

__all__ = [
    "ABCEnumMeta",
    "Extends",
    "Fields",
    "Refine",
    "Refines",
    "SearchExtends",
    "TypeWrap",
]


class Extends(abc.ABC):
    "Covariant comparison: `is_sub` = `==` or `_is_sub`. Subclasses override `_is_sub` only."

    @typing.final
    def is_sub(self, other: typing.Any, /) -> bool:
        "If `self` is under `other` (or equal)."

        return self == other or self._is_sub(other)

    def _is_sub(self, other: typing.Any, /) -> bool:
        "If `self` is strictly under `other`. Default: nothing is."

        return False


class SearchExtends(Extends, metaclass=abc.ABCMeta):
    "Under `other` if equal, or one of `_extends_bases()` is (fan-out search)."

    @abc.abstractmethod
    def _extends_bases(self) -> cabc.Sequence[Extends]:
        "The immediate bases that this extends."

        raise NotImplementedError

    def _is_sub(self, other: typing.Any, /) -> bool:
        return any(base.is_sub(other) for base in self._extends_bases())


class ABCEnumMeta(abc.ABCMeta, enum.EnumType):
    "Metaclass for enums subclassing `SearchExtends` (avoids the metaclass conflict)."


@dcls.dataclass(frozen=True)
class TypeWrap(Extends):
    "A Python class as a domain field: under = `issubclass`."

    cls: type

    def _is_sub(self, other: typing.Any, /) -> bool:
        return isinstance(other, TypeWrap) and issubclass(self.cls, other.cls)


_SIMPLE = bool, int, float, str, enum.Enum, type(None)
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
    Fields hold simple values only (`bool`, `int`, `float`, `str`, enums, `None`).
    Compared by `==` only.
    """

    def __post_init__(self) -> None:
        for key, val in vars(self).items():
            if not isinstance(val, _SIMPLE):
                raise TypeError(
                    f"Refine field {key!r} must be a simple type, got {type(val)=}."
                )

    def check_type(self, obj: typing.Any, /) -> None:
        "Checks on metadata (dtype, shape), safe on fake tensors."

    def check_data(self, obj: typing.Any, /) -> None:
        "Checks on real values (e.g. range)."


@dcls.dataclass(frozen=True)
class Refines(Extends):
    "A domain's refines, at most one per type. Under `other` if it has all of `other`'s."

    items: frozendict[type[Refine], Refine] = frozendict()

    @classmethod
    def of(cls, *refines: Refine) -> typing.Self:
        return cls(frozendict({type(r): r for r in refines}))

    def _is_sub(self, other: typing.Any, /) -> bool:
        return isinstance(other, Refines) and all(
            self.items.get(key) == val for key, val in other.items.items()
        )

    def get[R: Refine](self, cls: type[R], /) -> R | None:
        return self.items.get(cls)  # type: ignore[return-value]

    def check_type(self, obj: typing.Any, /) -> None:
        for r in self.items.values():
            r.check_type(obj)

    def check_data(self, obj: typing.Any, /) -> None:
        for r in self.items.values():
            r.check_data(obj)


@dcls.dataclass(frozen=True)
class Fields(Extends):
    """
    Named fields, each an `Extends`. Under `other` if it has all of `other`'s keys, each under.

    This is needed because some types do not know the fields statically.
    """

    items: frozendict[str, typing.Any] = frozendict()

    def _is_sub(self, other: typing.Any, /) -> bool:
        if not isinstance(other, Fields):
            return False

        for key, val in other.items.items():
            if key not in self.items or not self.items[key].is_sub(val):
                return False

        return True
