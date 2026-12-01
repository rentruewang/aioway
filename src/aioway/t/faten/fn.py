# Copyright (c) AIoWay Authors - All Rights Reserved

"An adaptor of `Faten` and `Thunk`, using `Faten` in fake modes."

import dataclasses as dcls
import typing

import loguru as L

from aioway.t.guards import is_aten_op
lazy from aioway.t import TorchDispThunk

from .faten import Faten, find_faten

__all__ = ["FatenThunk"]


@typing.final
@dcls.dataclass(frozen=True)
class FatenThunk:
    """
    `FatenThunk` wraps a `Faten` object, which is split out so as to declutter subclasses for `Thunk`.

    Each `Faten` is an implementation of an IR, and each IR can have multiple `Faten`s,
    each handling a subset of parameters (if `Faten.ok` is `False`, it's discarded.)
    """

    faten: Faten
    """
    The `Faten` object that ends up being selected.
    """

    original: TorchDispThunk
    "The original `TorchDispThunk` from which the `Faten` is translated."

    def __repr__(self) -> str:
        return repr(self.faten)

    def __call__(self):
        return self.faten()

    def inputs(self):
        yield from self.faten.inputs()

    @property
    def func(self):
        return self.original.func

    @property
    def args(self):
        return self.original.args

    @property
    def kwargs(self):
        return self.original.kwargs

    @classmethod
    def from_thunk(cls, thunk: TorchDispThunk) -> typing.Self | None:
        L.logger.trace("Resolving `Faten` object for {}", thunk)

        # For now, `Faten` only supports aten,
        # because `torchvision`, `torchcodec` rely on real data,
        # they do not have a good `Faten` to implement for now.
        # In those operations, real mode is force enabled right now.
        # See aioway#204 issue.
        if not is_aten_op(thunk.func):
            L.logger.trace("{} is not aten.", thunk)
            return None

        faten = find_faten(thunk)

        if faten is None:
            L.logger.trace("`Faten` for {} not found.", thunk)
            return None

        else:
            L.logger.trace("`Faten` for {} found: {}.", thunk, faten)
            return cls(faten=faten, original=thunk)
