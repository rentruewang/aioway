# Copyright (c) AIoWay Authors - All Rights Reserved

"The package reponsible for executing the `Thunk`s."

import contextlib as ctxl
import typing
from collections import abc as cabc

from aioway.ops.thunks import Thunk

__all__ = [
    "OpExec",
    "executor",
    "set_executor",
    "direct_op_exec",
]


def executor() -> OpExec:
    """
    The global executor that `Thunk` uses to execute itself.

    It's a function s.t. it stays unchanged until rebind during use.
    """

    return _op_exec


@ctxl.contextmanager
def set_executor[O: OpExec](executor: O) -> cabc.Generator[O]:
    global _op_exec

    before, _op_exec = _op_exec, executor
    try:
        yield executor
    finally:
        _op_exec = before


class OpExec[T = typing.Any](typing.Protocol):
    """
    This is the executor responsible for executing a `Thunk`.
    It does so by recursively executing its dependencies.
    """

    def __call__(self, op: Thunk[T]) -> T: ...


def direct_op_exec(op: Thunk) -> typing.Any:
    "Executes `op` directly, only calls `.execute()`."
    return op.execute()


_op_exec: OpExec = direct_op_exec
