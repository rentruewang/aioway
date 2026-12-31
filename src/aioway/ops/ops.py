# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway.t import RouteFatenMode, dict_tspec, is_fake_mode_on
lazy from aioway._signs import TSpecSign

lazy from ._utils import module_eq, module_hash
lazy from .funcs import Func, func_from_thunk
lazy from .thunks import thunk

__all__ = [
    "check_tspecs",
    "Op",
    "ValueOp",
    "ConstOp",
    "tensor_op",
    "EffectMixin",
    "OpTSpecMismatch",
]


_check_tspecs = False
"Whether `Op` calls are checked against `__tspec_sign__`, see `check_tspecs`."


class OpTSpecMismatch(ValueError):
    "The tspecs of a `Thunk` do not fit, e.g. an HF head with no signature yet."


class Op[T = typing.Any](nn.Module, abc.ABC):
    """
    A function: config in `__init__` (modules are submodules), the body in `forward`.

    Called eagerly on real values, or lazily with `thunk`.

    Unlike `nn.Module`, `Op` compares by content.
    So 2 "identical" `Op` registered in the same module it might be deduplicated.
    """

    def __init__(self) -> None:
        super().__init__()

        # TSpec checks, no-op outside `check_tspecs`.
        # Hooks are the official way of patching `__call__` in `nn.Module`.
        self.register_forward_pre_hook(_check_args, with_kwargs=True)
        self.register_forward_hook(_check_return)

    def __eq__(self, other) -> bool:
        return isinstance(other, nn.Module) and module_eq(self, other)

    def __hash__(self) -> int:
        return module_hash(self)

    @property
    def __tspec_sign__(self) -> TSpecSign:
        "The tspec signature, checked under `check_tspecs`. `NotImplemented` (default): unchecked."

        return NotImplemented

    @abc.abstractmethod
    def forward(self, *args, **kwargs) -> T:
        raise NotImplementedError

    def sync(self) -> cabc.Iterable[torch.Tensor]:
        """
        The mod/ref set in compiler, merged: the tensors used besides the inputs.
        Inputs are excluded, since they are explicit dependencies.

        Not used yet, as execution is linear.
        """

        return self.parameters()

    def apply(self, *args, **kwargs) -> Func:
        "`thunk`, as a function (`FuncInputOp` args become its parameters)."

        return func_from_thunk(thunk(self, *args, **kwargs))


class ValueOp[T = object](Op[T]):
    "Returns its input `value`, a `typ`."

    def __init__(self, typ: type[T] = object) -> None:
        super().__init__()
        self.typ = typ

    def forward(self, value: T) -> T:
        assert isinstance(value, self.typ), type(value)
        return value


class ConstOp[T = object](Op[T]):
    "Returns `value`, a constant."

    def __init__(self, value: T) -> None:
        super().__init__()
        self.value = value

    def forward(self) -> T:
        return self.value


class EffectMixin:
    "Marks a `Thunk` returning nothing, run for its effect (rendered as a statement by `codes`)."


# Utilities ====


def tensor_op() -> ValueOp[torch.Tensor]:
    return ValueOp(torch.Tensor)


@ctxl.contextmanager
def check_tspecs() -> cabc.Generator[None]:
    "Check every `Op` call (eager or lazy) against its `__tspec_sign__` in this scope."

    global _check_tspecs

    before = _check_tspecs
    _check_tspecs = True
    try:
        yield
    finally:
        _check_tspecs = before


def _check_args(op: Op, args, kwargs, /) -> None:
    if not _check_tspecs or (sign := op.__tspec_sign__) is NotImplemented:
        return

    bound = sign.bind(*args, **kwargs)
    with _route_if_fake():
        dict_tspec(sign.args_annot()).assert_is_in(bound.arguments)


def _check_return(op: Op, args, output, /) -> None:
    if not _check_tspecs or (sign := op.__tspec_sign__) is NotImplemented:
        return

    with _route_if_fake():
        sign.return_annotation.assert_is_in(output)


def _route_if_fake() -> typing.ContextManager:
    # Value checks on fake tensors are data dependent: route them. Real ones run as is.
    return RouteFatenMode().activate() if is_fake_mode_on() else ctxl.nullcontext()
