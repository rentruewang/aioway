# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
from collections import abc as cabc

import loguru as L

from aioway._signs import Sign
from aioway._utils import render_fcall_str

__all__ = ["cmd", "list_cmds", "Cmd", "CmdThunk"]

_CMDS: list[Cmd] = []


def cmd():
    """
    Mark a function as a command: a plain imperative function, run when called.

    Positional parameters take the data, keyword-only parameters are settings,
    e.g. `train(model, objective, data, steps=200)`.
    Dispatching happens inside the body, so commands are never rewritten (unlike `Op`).

    Usage::

        @cmd()
        def train(model, objective, data, *, steps: int = 200) -> None: ...
    """

    def decorator[**P, T](func: cabc.Callable[P, T]) -> Cmd[P, T]:
        command = Cmd(func)

        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return func(*args, **kwargs)

        return command

    return decorator


def list_cmds():
    "Return the commands that are currently listed."
    return _CMDS


class Cmd[**P, T]:
    """
    A command made by `@cmd()`. Calling it logs the call and runs the function.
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

        return CmdThunk(self.func, *args, **kwargs)

    @property
    def __signature__(self) -> inspect.Signature:
        return self.sign.to_inspect()

    @property
    def func(self) -> cabc.Callable[P, T]:
        return self._func

    @property
    def sign(self) -> Sign:
        return Sign.from_callable(self.func)


class CmdThunk[**P, T]:
    "A command with its arguments bound, not yet run."

    def __init__(
        self, func: cabc.Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        self._func = func
        self._args = args
        self._kwargs = kwargs

    def __call__(self) -> T:
        return self.func(*self.args, **self.kwargs)

    @property
    def func(self) -> cabc.Callable[P, T]:
        return self._func

    @property
    def args(self):
        return self._args

    @property
    def kwargs(self):
        return self._kwargs
