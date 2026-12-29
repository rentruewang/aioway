# Copyright (c) AIoWay Authors - All Rights Reserved

import typing
from collections import abc as cabc

from torch import nn

from aioway._signs import SIGN_RULES, Sign, sign_from_callable
from aioway._utils import is_nn_type

from .ops import Op, Thunk
lazy from .funcs import Func

__all__ = [
    "CallOp",
    "ModuleOp",
    "nn_forward_sign",
    "thunk",
    "call_op",
    "call_thunk",
    "is_module_thunk",
    "module_op_of",
]


class CallOp[F: cabc.Callable = cabc.Callable](Op):
    "Calls `func`."

    def __init__(self, func: F) -> None:
        super().__init__()
        self.func = func

    @typing.override
    def forward(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    @property
    def sign(self) -> Sign:
        return sign_from_callable(self.func)


class ModuleOp[M: nn.Module = nn.Module](CallOp[M]):
    """
    Calls `func`, an `nn.Module` (a submodule, its params are `sync`).

    A separate class (not just `CallOp`): a future signature enforcement point.
    """

    @property
    @typing.override
    def sign(self) -> Sign:
        return nn_forward_sign(self.func)


def nn_forward_sign(module: nn.Module | type[nn.Module]) -> Sign:
    """
    Get the signature of `.forward` function, excluding `self`,
    from type or instance of `nn.Module`.
    """

    if isinstance(module, nn.Module):
        module = type(module)

    if not is_nn_type(module):
        raise TypeError(f"{module=} should be a subclass of `nn.Module`.")

    return sign_from_callable(module.forward).drop_first()


@SIGN_RULES.register(lambda f: isinstance(f, nn.Module))
def _nn_module_sign(module: cabc.Callable) -> Sign:
    assert isinstance(module, nn.Module), module
    return nn_forward_sign(module)


# Utilities ====


def thunk[T](op: Op[T], /, *args, **kwargs) -> Thunk[T]:
    "Apply `op` on `args` / `kwargs` (values or `Thunk`s, any pytree) lazily. A `Func` is inlined."

    if isinstance(op, Func):
        return op.inline(*args, **kwargs)

    return Thunk(op, _thunk_sign(op).bind(*args, **kwargs))


def call_op(func: cabc.Callable) -> Op:
    """
    Dispatch the given callable function into an `Op`.
    """

    if isinstance(func, nn.Module):
        return ModuleOp(func)

    if callable(func):
        return CallOp(func)

    raise TypeError(f"The given {func=} should be callable.")


def call_thunk(
    func: cabc.Callable,
    args: tuple[typing.Any, ...] = (),
    kwargs: dict[str, typing.Any] | None = None,
) -> Thunk:
    "`func` called on `args` / `kwargs`, as a `Thunk`. A `ModuleOp` if `func` is an `nn.Module`."

    op = call_op(func)
    return thunk(op, *args, **(kwargs or {}))


def is_module_thunk(thunk: Thunk) -> bool:
    "Whether `thunk` applies a `ModuleOp`."
    return isinstance(thunk.op, ModuleOp)


def module_op_of(thunk: Thunk) -> ModuleOp:
    "The `ModuleOp` that `thunk` applies."

    if isinstance(thunk.op, ModuleOp):
        return thunk.op

    raise TypeError(f"Not a module call: {thunk}.")


def _thunk_sign(op: Op) -> Sign:
    "The signature `thunk` binds to: `__tspec_sign__`, else `forward`'s."

    if (sign := op.__tspec_sign__) is not NotImplemented:
        return sign

    # Use the `.forward` signature (no types).
    else:
        return nn_forward_sign(op)
