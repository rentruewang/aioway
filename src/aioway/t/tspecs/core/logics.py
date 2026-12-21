# Copyright (c) AIoWay Authors - All Rights Reserved

"Logic tspecs: `AndTSpec`, `OrTSpec`, `NotTSpec`, built with `&`, `|`, `~` on `TSpec`s."

import typing

from aioway.t.overrides import has_real

from .tspecs import TSpec

__all__ = ["AndTSpec", "OrTSpec", "NotTSpec"]


class AndTSpec(TSpec):
    "Valid if valid for all `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, all must pass."

    def __str__(self) -> str:
        return "(" + " & ".join(map(str, self.tspecs)) + ")"

    def is_in(self, obj: typing.Any, /) -> bool:
        return all(tspec.is_in(obj) for tspec in self.tspecs)


class OrTSpec(TSpec):
    "Valid if valid for any of `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, one must pass."

    def __str__(self) -> str:
        return "(" + " | ".join(map(str, self.tspecs)) + ")"

    def is_in(self, obj: typing.Any, /) -> bool:
        return any(tspec.is_in(obj) for tspec in self.tspecs)


class NotTSpec(TSpec):
    "Valid if `tspec` rejects it."

    tspec: TSpec
    "The tspec to invert."

    def __str__(self) -> str:
        return f"~{self.tspec}"

    def is_in(self, obj: typing.Any, /) -> bool:
        # Fake values can't be rejected for sure (value checks pass on fake).
        if not has_real(obj):
            return super().is_in(obj)

        return super().is_in(obj) and not self.tspec.is_in(obj)
