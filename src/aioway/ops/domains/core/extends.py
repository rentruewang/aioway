# Copyright (c) AIoWay Authors - All Rights Reserved

"`Extends`: the base of every covariantly compared domain field. Only `is_sub`."

import abc
import dataclasses as dcls
import enum
import typing
from collections import abc as cabc

lazy from .domains import Domain

__all__ = [
    "ABCEnumMeta",
    "ComposedSearchExtends",
    "Extends",
    "Fields",
    "Refine",
    "Refines",
    "SearchExtends",
    "TypeReq",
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


# Search ====


class SearchExtends(Extends, metaclass=abc.ABCMeta):
    "Under `other` if equal, or one of `_extends_bases()` is (fan-out search)."

    @abc.abstractmethod
    def _extends_bases(self) -> cabc.Sequence[Extends]:
        "The immediate bases that this extends."

        raise NotImplementedError

    def _is_sub(self, other: typing.Any, /) -> bool:
        bases = self._extends_bases()
        return any(base.is_sub(other) for base in bases) or super()._is_sub(other)


class ComposedSearchExtends(SearchExtends):
    "Different type: `SearchExtends`. Same type: field by field."

    def _is_sub(self, domain: typing.Any, /) -> bool:
        # If type is not equal, must be a super type.
        if type(self) is not type(domain):
            return super()._is_sub(domain)

        # Type is equal. E.g. `list[Image] <= list[Any]`.
        # Drop the container, compare if `Image <= Any`.
        # Same keys, every field is an `Extends`, compared with `is_sub`.
        assert isinstance(self, Domain), "Mix into a `Domain`."
        ours = self.__domain_fields__
        theirs = domain.__domain_fields__

        if ours.keys() != theirs.keys():
            return False

        return all(val.is_sub(theirs[key]) for key, val in ours.items())

    @typing.override
    def _extends_bases(self) -> cabc.Sequence[Domain]:
        """
        The immediate base types that this base `Domain` extends.

        For example, an `Image` is a `Grid`.
        """

        return []


class ABCEnumMeta(abc.ABCMeta, enum.EnumType):
    "Metaclass for enums subclassing `SearchExtends` (avoids the metaclass conflict)."


@dcls.dataclass(frozen=True)
class TypeReq(Extends):
    "A Python class as a domain field: under = `issubclass`."

    cls: type

    def _is_sub(self, other: typing.Any, /) -> bool:
        return isinstance(other, TypeReq) and issubclass(self.cls, other.cls)


_SIMPLE = bool, int, float, str, enum.Enum
"The only value types a `Refine` field may hold."


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
class _RefineDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True, kw_only=True)(cls)


# Refine, the tags that compare with `==` ====


class Refine(Extends, _RefineDclsMixin):
    """
    Value facts that narrow a domain, e.g. `AudioRefine(sample_rate=16000)`, a dtype, a range.
    This is the value part of a dependent type (which `Domain`s are).

    Refine uses `==` as `is_sub`.

    Named after refinement types (`{x: T | P(x)}`: a base type plus a predicate on its values),
    as the domain is the base type and this is the predicate. Alternatives rejected:
    `Meta` (vague), `Param` (clashes with torch `nn.Parameter`), `Tag` / `Label` (read as
    descriptive, ignored by compare), `Ref` (reads as reference), `Index` (jargon).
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

    def _is_sub(self, other: typing.Any, /) -> bool:
        if not isinstance(other, Refines):
            return False

        # Compare. Self is a sub if it's a subset.
        return all(self.items.get(key) == val for key, val in other.items.items())

    def get[R: Refine](self, cls: type[R], /) -> R | None:
        if (result := self.items.get(cls)) is None:
            return None
        else:
            assert isinstance(result, cls), cls
            return result

    def check_type(self, obj: typing.Any, /) -> None:
        for r in self.items.values():
            r.check_type(obj)

    def check_data(self, obj: typing.Any, /) -> None:
        for r in self.items.values():
            r.check_data(obj)

    @classmethod
    def of(cls, *refines: Refine) -> typing.Self:
        return cls(frozendict({type(r): r for r in refines}))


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
