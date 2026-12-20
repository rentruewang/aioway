# Copyright (c) AIoWay Authors - All Rights Reserved

"The package reponsible for executing the `Thunk`s."

import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway.ops.ops import Thunk

from .reqs import TSpecReqs

__all__ = [
    "OpExec",
    "executor",
    "set_executor",
    "direct_op_exec",
    "disable_tspec_checks",
    "TSpecCheckOpExec",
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


@ctxl.contextmanager
def disable_tspec_checks() -> cabc.Generator[None]:
    "Temporarily execute with `direct_op_exec`, without the run time tspec checks."

    with set_executor(direct_op_exec):
        yield


@dcls.dataclass
class TSpecCheckOpExec(OpExec):
    """
    Checks each result against its tspec, and what its consumers require of it.

    The requirements are collected on the outermost call, and reused by the nested ones.
    """

    fallback: OpExec = dcls.field(default_factory=executor)
    "Executes the `Thunk`s."

    reqs: TSpecReqs = dcls.field(default_factory=TSpecReqs, init=False, repr=False)
    "The requirements during an evaluation."

    def __call__(self, op: Thunk) -> typing.Any:
        # `.reqs` is set when it's nested.
        ctx = ctxl.nullcontext() if self.reqs else self.collect_reqs(op)

        with ctx:
            return self._checked(op)

    @ctxl.contextmanager
    def collect_reqs(self, op: Thunk):
        self.reqs = TSpecReqs.collect(op)
        try:
            yield
        finally:
            self.reqs = TSpecReqs()

    def _checked(self, op: Thunk) -> typing.Any:
        result = self.fallback(op)
        self.reqs.check_result(op, result)
        return result


_op_exec: OpExec = TSpecCheckOpExec(fallback=direct_op_exec)
