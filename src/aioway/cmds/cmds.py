# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing
from collections import abc as cabc

import loguru as L

from aioway._signs import CallSign, call_sign_from_callable
from aioway._utils import render_fcall_str

__all__ = [
    "func_cmd",
    "iter_cmd",
    "list_cmds",
    "Cmd",
    "CmdIter",
    "FuncCmd",
    "IterCmd",
]

_CMDS: list[Cmd] = []


def func_cmd():
    """
    Mark a function as a command: a plain imperative function, run to completion when called.

    Positional parameters take the data, keyword-only parameters are settings,
    e.g. `train(model, objective, data, steps=200)`.
    Dispatching happens inside the body, so commands are never rewritten (unlike `Op`).

    Usage::

        @func_cmd()
        def train(model, objective, data, *, steps: int = 200) -> None: ...
    """

    def decorator[**P, T](func: cabc.Callable[P, T]) -> FuncCmd[P, T]:
        return FuncCmd(func)

    return decorator


def iter_cmd():
    """
    Mark a function as an iterating command, like a generator function: calling it returns a `CmdIter`,
    so the caller can run one step at a time instead of all of them.
    The function returns a `CmdIter`, i.e. an iterator with `__length_hint__`, e.g. epochs left.

    Usage::

        @iter_cmd()
        def fit(model, data, *, epochs: int = 10) -> CmdIter[Result]: ...
    """

    def decorator[**P, Y](func: cabc.Callable[P, CmdIter[Y]]) -> IterCmd[P, Y]:
        return IterCmd(func)

    return decorator


def list_cmds():
    "Return the commands that are currently listed."
    return _CMDS


# protocols ====


@typing.runtime_checkable
class Cmd[**P, T](typing.Protocol):
    "A command, listed in `list_cmds`: its name and signature are kept (for MCP later)."

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T: ...

    @property
    def __name__(self) -> str: ...


class CmdIter[Y](typing.Protocol):
    "What an `IterCmd` returns: an iterator that knows roughly how many steps are left."

    def __iter__(self) -> typing.Self: ...

    def __next__(self) -> Y: ...

    def __length_hint__(self) -> int: ...


# wrappers ====


class _Cmd[**P, T]:
    "Shared by `FuncCmd` and `IterCmd`. Calling it logs the call and runs the function."

    def __init__(self, func: cabc.Callable[P, T]) -> None:
        self._func = func
        self.__doc__ = func.__doc__
        _CMDS.append(self)

    @property
    def __name__(self) -> str:
        return self.func.__name__

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        L.logger.info(_call_str(self.func, args, kwargs))
        return self.func(*args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        return self.sign.to_inspect()

    @property
    def func(self) -> cabc.Callable[P, T]:
        return self._func

    @property
    def sign(self) -> CallSign:
        return call_sign_from_callable(self.func)


class FuncCmd[**P, T](_Cmd[P, T]):
    "What `@func_cmd()` returns: calling it runs to completion and returns the result."


class IterCmd[**P, Y](_Cmd[P, CmdIter[Y]]):
    "What `@iter_cmd()` returns: like a generator function, calling it returns a `CmdIter`."


def _call_str(func: cabc.Callable, args: tuple, kwargs: dict) -> str:
    "`cmd::name(args, kwargs)`, for the log."

    return "cmd::" + render_fcall_str(
        func.__name__,
        *[repr(a) for a in args],
        **{k: repr(v) for k, v in kwargs.items()},
    )
