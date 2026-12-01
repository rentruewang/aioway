# Copyright (c) AIoWay Authors - All Rights Reserved

"Some pre-bundled implementations for thunks."

import contextlib as ctxl
import dataclasses as dcls
import typing

import loguru as L
import rich

from .attrs import replace_tensors_with_attr
from .faten import FatenThunk
from .overrides import (
    TorchDispMode,
    TorchDispThunk,
    TorchFuncMode,
    TorchFuncThunk,
    clone_fake_tensor,
)

__all__ = [
    "route_aten_mode",
    "clone_in_fake_mode",
    "PrintTorchFunc",
    "PrintTorchDisp",
    "LogTorchFunc",
    "LogTorchDisp",
]


@TorchDispMode.function
def route_aten_mode(thunk: TorchDispThunk) -> object:
    """
    Route `torch.aten` calls to `FatenThunk` for some `aioway` specific functionalities.
    """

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


@ctxl.contextmanager
def clone_in_fake_mode():
    """
    Automatically call `.clone()` on all tensors in the torch dispatch mode.

    This is useful to force a new `id` s.t. the tracking won't fail.
    """

    # Clone the fake tensors, to prevent `FakeTensor` reuse. Should be cheap.
    #
    # Note: activate both function mode and dispatch mode,
    # because some times torch bypass dispatch mode as an optimization.
    with clone_in_fake_function.activate(), clone_in_fake_dispatch.activate():
        yield


@TorchDispMode.function
def clone_in_fake_dispatch(thunk: TorchDispThunk) -> object:
    result = thunk()
    return clone_fake_tensor(result)


@TorchFuncMode.function
def clone_in_fake_function(thunk: TorchFuncThunk) -> object:
    result = thunk()
    return clone_fake_tensor(result)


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
