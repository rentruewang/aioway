# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing
from collections import abc as cabc

import loguru as L

from aioway._signs import Sign
from aioway._utils import render_fcall_str

__all__ = [
    "func_cmd",
    "iter_cmd",
    "list_cmds",
    "Cmd",
    "IterCmd",
    "CmdThunk",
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

    def decorator[**P, T](func: cabc.Callable[P, T]) -> Cmd[P, T]:
        return Cmd(func)

    return decorator


def iter_cmd():
    """
    Mark a function as an iterating command: calling it returns an iterator,
    so the caller can run one step at a time instead of all of them.
    The function returns an `IterCmd`, i.e. an iterator with `__length_hint__`, e.g. epochs left.

    Usage::

        @iter_cmd()
        def fit(model, data, *, epochs: int = 10) -> IterCmd[Result]: ...
    """

    def decorator[**P, Y](func: cabc.Callable[P, IterCmd[Y]]) -> Cmd[P, IterCmd[Y]]:
        return Cmd(func)

    return decorator


def list_cmds():
    "Return the commands that are currently listed."
    return _CMDS


class Cmd[**P, T]:
    """
    A command made by `@func_cmd()` or `@iter_cmd()`. Calling it logs the call and runs the function.
    It keeps the function's name, docstring and signature, the place MCP hooks in later.
    (No class docstring: the `__doc__` property below would override it.)
    """

    def __init__(self, func: cabc.Callable[P, T]) -> None:
        self._func = func
        _CMDS.append(self)

    @property
    def __name__(self) -> str:
        return self.func.__name__

    @property
    def __doc__(self) -> str | None:
        return self.func.__doc__

    @__doc__.setter
    def __doc__(self, doc: str | None) -> None:
        self.func.__doc__ = doc

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        # Log each call.
        func_call = render_fcall_str(
            self.__name__,
            *[repr(a) for a in args],
            **{k: repr(v) for k, v in kwargs.items()},
        )
        L.logger.info("cmd::" + func_call)

        return self.func(*args, **kwargs)

    def thunk(self, *args: P.args, **kwargs: P.kwargs) -> CmdThunk[P, T]:
        "Bind the arguments without running the command."

        return CmdThunk(self, *args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        return self.sign.to_inspect()

    @property
    def func(self) -> cabc.Callable[P, T]:
        return self._func

    @property
    def sign(self) -> Sign:
        return Sign.from_callable(self.func)


class IterCmd[Y](typing.Protocol):
    "What an `@iter_cmd()` returns: an iterator that knows roughly how many steps are left."

    def __iter__(self) -> typing.Self: ...

    def __next__(self) -> Y: ...

    def __length_hint__(self) -> int: ...


class CmdThunk[**P, T]:
    "A command with its arguments bound, not yet run."

    def __init__(self, cmd: Cmd[P, T], *args: P.args, **kwargs: P.kwargs) -> None:
        self._cmd = cmd
        self._args = args
        self._kwargs = kwargs

    def __call__(self) -> T:
        # Through `Cmd.__call__`, so the call is logged.
        return self.cmd(*self.args, **self.kwargs)

    @property
    def cmd(self) -> Cmd[P, T]:
        return self._cmd

    @property
    def args(self):
        return self._args

    @property
    def kwargs(self):
        return self._kwargs
