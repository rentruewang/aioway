# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
from collections import abc as cabc

from torch import nn

from aioway._signs import SIGN_RULES, CallSign, call_sign_from_callable
from aioway._utils import is_nn_type

from .ops import Op

__all__ = [
    "CallOp",
    "ModuleOp",
    "ModuleCallOp",
    "nn_forward_sign",
]


class CallOp[F: cabc.Callable](Op):
    "Calls `func`."

    def __init__(self, func: F) -> None:
        super().__init__()
        self.func = func

    def forward(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    @property
    def sign(self) -> CallSign:
        return call_sign_from_callable(self.func)


class ModuleOp(Op, abc.ABC):
    "An `Op` wrapping an `nn.Module`."

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module


class ModuleCallOp(ModuleOp):
    "Calls `module`."

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @property
    def sign(self) -> CallSign:
        return nn_forward_sign(self.module)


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
