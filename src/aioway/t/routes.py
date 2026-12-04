# Copyright (c) AIoWay Authors - All Rights Reserved

"Some pre-bundled implementations for thunks."

import dataclasses as dcls
import functools
import typing

import loguru as L
import rich
from torch import _decomp

from .attrs import replace_tensors_with_attr
from .faten import FatenThunk
from .guards import is_aten_op, is_core_aten_op
from .overrides import (
    TorchDispMode,
    TorchDispThunk,
    TorchFuncMode,
    TorchFuncThunk,
)

__all__ = [
    "RouteAtenMode",
    "DecomposeAtenMode",
    "PrintTorchFunc",
    "PrintTorchDisp",
    "LogTorchFunc",
    "LogTorchDisp",
]


@dcls.dataclass
class RouteAtenMode(TorchDispMode):
    """
    Route `torch.aten` calls to `FatenThunk` for some `aioway` specific functionalities.
    """

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        fn: FatenThunk | TorchDispThunk

        if (found := FatenThunk.from_thunk(thunk)) is not None:
            fn = found

        # Cannot find corresponding operator, set it to the input `thunk`.
        else:
            fn = thunk

        assert isinstance(fn, TorchDispThunk | FatenThunk), type(fn)

        # Here, `FatenThunk` would do its magic and overwrite functions.
        try:
            return fn()
        except Exception as e:
            L.logger.error("{} raises an error.", fn)
            raise RuntimeError(f"{fn!r}") from e


@dcls.dataclass
class DecomposeAtenMode(TorchDispMode):
    """
    Decompose non-core aten ops into core aten ops before they reach `RouteAtenMode`.
    Enter it after `RouteAtenMode` so it sits on top.
    """

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        func = thunk.func

        if not is_aten_op(func) or is_core_aten_op(func):
            return thunk()

        # The core decompositions is Python level, only decomposes sometimes.
        # `OpOverload.decompose()` is C++ level `decompose`, always run.
        # If missing the function will return `NotImplemented`.
        decomp = _core_aten_decompositions().get(func, func.decompose)

        # Re-enter so the ops emitted by `decomp` are decomposed too.
        with self.activate():
            result = decomp(*thunk.args, **thunk.kwargs)

        # No decomposition (e.g. `copy_`), run as is.
        if result is NotImplemented:
            return thunk()

        return result


@functools.cache
def _core_aten_decompositions() -> dict:
    # Materialize, `CustomDecompTable.get` misses its lazily loaded entries.
    return dict(_decomp.core_aten_decompositions().items())


class _HasRichFlagMixin:
    def __init__(self, rich: bool = False) -> None:
        super().__init__()
        self._rich = rich


class PrintTorchFunc(_HasRichFlagMixin, TorchFuncMode):
    @typing.override
    def run(self, thunk: TorchFuncThunk, /) -> object:
        return _TorchThunkPrinter(rich=self._rich)(thunk)


class PrintTorchDisp(_HasRichFlagMixin, TorchDispMode):
    @typing.override
    def run(self, thunk: TorchDispThunk, /) -> object:
        return _TorchThunkPrinter(rich=self._rich)(thunk)


@dcls.dataclass(frozen=True)
class _TorchThunkPrinter:
    rich: bool
    "Use rich for printing."

    def __call__(self, thunk: TorchFuncThunk | TorchDispThunk) -> object:
        self.print("invoke", thunk)
        result = thunk()
        self.print("return", thunk, "->", replace_tensors_with_attr(result))
        return result

    @property
    def print(self):
        return rich.print if self.rich else print


@dcls.dataclass
class LogTorchFunc(TorchFuncMode):
    """
    Log every call to function mode.
    """

    level: int
    "The level to log to."

    @typing.override
    def run(self, thunk: TorchFuncThunk) -> object:
        result = thunk()
        L.logger.log(self.level, "{}", thunk)
        return result


@dcls.dataclass
class LogTorchDisp(TorchDispMode):
    """
    Log every call to dispatch mode.
    """

    level: int
    "The level to log to."

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        result = thunk()
        L.logger.log(self.level, "{}", thunk)
        return result
