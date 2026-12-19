# Copyright (c) AIoWay Authors - All Rights Reserved

"Logic tspecs: `AndTSpec`, `OrTSpec`, `NotTSpec`, built with `&`, `|`, `~` on `TSpec`s."

import typing
from collections import abc as cabc

from .tspecs import AnyTSpec, InvalidValueForTSpec, TSpec

__all__ = ["AndTSpec", "OrTSpec", "NotTSpec"]


class AndTSpec(TSpec):
    "Valid if valid for all `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, all must pass."

    def __str__(self) -> str:
        return "(" + " & ".join(map(str, self.tspecs)) + ")"

    def check_type(self, obj: typing.Any, /) -> None:
        for tspec in self.tspecs:
            tspec.check_type(obj)

    def check_data(self, obj: typing.Any, /) -> None:
        for tspec in self.tspecs:
            tspec.check_data(obj)

    def _is_sub(self, tspec: typing.Any, /) -> bool:
        # Under `tspec` if any part is (AND is more narrow).
        return any(d.is_sub(tspec) for d in self.tspecs) or super()._is_sub(tspec)


class OrTSpec(TSpec):
    "Valid if valid for any of `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, one must pass."

    def __str__(self) -> str:
        return "(" + " | ".join(map(str, self.tspecs)) + ")"

    def check_type(self, obj: typing.Any, /) -> None:
        _any([lambda d=d: d.check_type(obj) for d in self.tspecs])

    def check_data(self, obj: typing.Any, /) -> None:
        # Type and data must pass on the same part.
        _any([lambda d=d: d.check(obj) for d in self.tspecs])

    def _is_sub(self, tspec: typing.Any, /) -> bool:
        # Under `tspec` if every part is (OR is more broad).
        return all(d.is_sub(tspec) for d in self.tspecs) or super()._is_sub(tspec)


class NotTSpec(TSpec):
    "Valid if `tspec` rejects it."

    tspec: TSpec
    "The tspec to invert."

    def __str__(self) -> str:
        return f"~{self.tspec}"

    def check_data(self, obj: typing.Any, /) -> None:
        # Fake values can't be rejected for sure, so all in `check_data`.
        if obj in self.tspec:
            raise InvalidValueForTSpec(f"{obj!r} is in {self.tspec}")

    def _is_sub(self, tspec: typing.Any, /) -> bool:
        # `~a <= ~b` iff `b <= a`.
        if isinstance(tspec, NotTSpec):
            return tspec.tspec.is_sub(self.tspec)

        return isinstance(tspec, AnyTSpec)


def _any(checks: cabc.Sequence[cabc.Callable[[], None]]) -> None:
    "Pass if any check passes, else raise all errors."

    errors: list[InvalidValueForTSpec] = []
    for check in checks:
        try:
            check()
        except InvalidValueForTSpec as e:
            errors.append(e)
        else:
            return

    raise InvalidValueForTSpec(f"None passed: {errors}")
