# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
from collections import abc as cabc

import loguru as L

from aioway._signs import Sign
from aioway._utils import render_fcall_str

__all__ = ["cmd"]


def cmd():
    def decorator[**P, T](func: cabc.Callable[P, T]) -> Cmd[P, T]:
        command = Cmd(func)

        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return func(*args, **kwargs)

        return command

    return decorator


class Cmd[**P, T]:
    def __init__(self, func: cabc.Callable[P, T]) -> None:
        self._func = func

    @property
    def __name__(self) -> str:
        return self.func.__name__

    @property
    def __qualname__(self) -> str:
        return self.func.__qualname__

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
            *[str(a) for a in args],
            **{k: str(v) for k, v in kwargs.items()},
        )
        L.logger.info("cmd::" + func_call)

        return self.func(*args, **kwargs)

    def thunk(self, *args: P.args, **kwargs: P.kwargs) -> CmdThunk[P, T]:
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
    def __init__(
        self, func: cabc.Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        self._func = func
        self._args = args
        self._kwargs = kwargs

    @property
    def func(self) -> cabc.Callable[P, T]:
        return self._func

    @property
    def args(self):
        return self._args

    @property
    def kwargs(self):
        return self._kwargs
