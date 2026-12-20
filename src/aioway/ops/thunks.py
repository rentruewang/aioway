# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway._signs import SIGN_RULES, CallSign, call_sign_from_callable
from aioway._utils import is_nn_type

from ._utils import exec_nested_ops
from .ops import Op, OpThunk, Thunk

__all__ = [
    "CallOp",
    "CallThunk",
    "ModuleCallThunk",
    "ModuleThunk",
    "nn_forward_sign",
    "call_thunk",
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
    def sign(self) -> CallSign:
        return call_sign_from_callable(self.func)


class CallThunk[F: cabc.Callable](Thunk):
    """
    The base class denoting a function call.
    """

    func: F
    """
    The function that the module stores.
    """

    args: tuple[typing.Any, ...]
    """
    The arguments tuple.
    """

    kwargs: dict[str, typing.Any]
    """
    The mapping storing kwargs.
    """

    @typing.override
    def execute(self):
        args = exec_nested_ops(self.args)
        kwargs = exec_nested_ops(self.kwargs)

        return self.func(*args, **kwargs)

    @property
    def sign(self) -> CallSign:
        return call_sign_from_callable(self.func)


class ModuleThunk(Thunk[typing.Any], abc.ABC):
    """
    A marker that the `Thunk` is an `nn.Module`.
    """

    @property
    @abc.abstractmethod
    def net(self) -> nn.Module:
        """
        The underlying `nn.Module`.
        """
        raise NotImplementedError

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return self.net.parameters()


class ModuleCallThunk(CallThunk[nn.Module], ModuleThunk):
    """
    The `nn.Module` version of `CallThunk`.
    """

    func: nn.Module
    "The `nn.Module` held by the expression."

    @property
    def sign(self) -> CallSign:
        return nn_forward_sign(self.func)

    @property
    def net(self) -> nn.Module:
        return self.func


def nn_forward_sign(module: nn.Module | type[nn.Module]) -> CallSign:
    """
    Get the signature of `.forward` function, excluding `self`,
    from type or instance of `nn.Module`.
    """

    if isinstance(module, nn.Module):
        module = type(module)

    if not is_nn_type(module):
        raise TypeError(f"{module=} should be a subclass of `nn.Module`.")

    return call_sign_from_callable(module.forward).drop_first()


@SIGN_RULES.register(lambda f: isinstance(f, nn.Module))
def _nn_module_sign(module: cabc.Callable) -> CallSign:
    assert isinstance(module, nn.Module), module
    return nn_forward_sign(module)


# Utilities ====


def call_thunk(
    func: cabc.Callable,
    args: tuple[typing.Any, ...] = (),
    kwargs: dict[str, typing.Any] | None = None,
) -> OpThunk:
    "`func` called on `args` / `kwargs`, as a `Thunk`."
    return CallOp(func).thunk(*args, **(kwargs or {}))
