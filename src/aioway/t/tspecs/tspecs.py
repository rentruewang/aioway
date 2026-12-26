# Copyright (c) AIoWay Authors - All Rights Reserved

"TSpec are a set of common 'type's we support."

import abc
import dataclasses as dcls
import typing

from aioway.t.cols import is_tensor_container, is_tensor_or_none_container

lazy from .logics import AndTSpec, NotTSpec, OrTSpec

__all__ = [
    "TSpec",
    "InvalidValueForTSpec",
    "NotNullTSpec",
    "UnitTSpec",
    "AnyTSpec",
    "any_tspec",
    "not_null_tspec",
]


class InvalidValueForTSpec(AssertionError):
    """
    Raised by `assert_is_in` if the value is not accepted. An `AssertionError`, like torchrl.
    """


@typing.dataclass_transform(frozen_default=True, field_specifiers=(dcls.field,))
class _TSpecDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True)(cls)


class TSpec[T = typing.Any](_TSpecDclsMixin, abc.ABC):
    """
    What a batch of data means, on top of its shape and dtype.
    E.g. an image, tokens, a distribution over labels.

    Made of:

    - Contracts: can be checked on the data, e.g. shape, dtype, range, sums to 1.
    - Tags: what the data can't show, e.g. the sample rate, which text encoder
      made it, what a dim is (time, height, width).

    So 2 tensors can pass the same contracts and still have different `TSpec`s.
    """

    def __contains__(self, value: T) -> bool:
        return self.is_in(value)

    def __and__(self, other: TSpec, /) -> TSpec:
        "Valid for both, see `AndTSpec`."

        return AndTSpec(_flatten(AndTSpec, self) + _flatten(AndTSpec, other))

    def __or__(self, other: TSpec, /) -> TSpec:
        "Valid for either, see `OrTSpec`."

        return OrTSpec(_flatten(OrTSpec, self) + _flatten(OrTSpec, other))

    def __invert__(self) -> TSpec:
        "Valid if this rejects it, see `NotTSpec`."

        return NotTSpec(self)

    @typing.final
    def assert_is_in(self, obj: T, /) -> None:
        "Raises `InvalidValueForTSpec` (an `AssertionError`) if not `is_in`. Override `is_in`, not this."

        if not self.is_in(obj):
            raise InvalidValueForTSpec(f"{type(obj).__name__} is not in {self}")

    def is_in(self, obj: T, /) -> bool:
        """
        If `obj` is valid. Default: a tensor or none container.

        Value checks need real data: for fake values, callers enter `RouteFatenMode` explicitly
        (value comparisons are then `True`, shape / dtype are still checked).
        """

        return obj is None or is_tensor_or_none_container(obj)


class NotNullTSpec(TSpec):
    "Any tensor container (no `None`s)."

    def __str__(self) -> str:
        return "NOT_NULL"

    def is_in(self, obj, /) -> bool:
        return is_tensor_container(obj)


class UnitTSpec(TSpec[None]):
    """
    Only `None`. The tspec of effect `Thunk`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def is_in(self, obj: None, /) -> bool:
        return obj is None


# Some other tspec implementations ====


class AnyTSpec(TSpec):
    """
    Accepts any value. The top of the `TSpec` hierarchy.
    """

    def __str__(self) -> str:
        return "ANY"


def _flatten(cls: type[AndTSpec | OrTSpec], tspec: typing.Any) -> tuple[TSpec, ...]:
    "`(a & b) & c` -> parts `(a, b, c)`, same for `|`, at any depth."

    if type(tspec) is not cls:
        assert isinstance(tspec, TSpec)
        return (tspec,)

    return tuple(part for d in tspec.tspecs for part in _flatten(cls, d))


# Constructors ====


def any_tspec() -> AnyTSpec:
    "Any value."

    return AnyTSpec()


def not_null_tspec() -> NotNullTSpec:
    "Any tensor container, no `None`s."

    return NotNullTSpec()
