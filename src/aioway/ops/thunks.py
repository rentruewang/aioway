# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

from torch import nn

from aioway._signs import SIGN_RULES, CallSign, call_sign_from_callable
from aioway._utils import is_nn_type
from aioway.t import Domain, NotNullDomain

from ._utils import exec_nested_ops
from .ops import Op

__all__ = ["CallOp", "ModuleThunkOp", "ModuleOp", "nn_forward_sign"]


class CallOp[F: cabc.Callable](Op):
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

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [NotNullDomain() for _ in self.__deps__]

    @typing.override
    def _infer_domain(self) -> Domain:
        return NotNullDomain()

    @typing.override
    def execute(self):
        args = exec_nested_ops(self.args)
        kwargs = exec_nested_ops(self.kwargs)

        return self.func(*args, **kwargs)

    @property
    def sign(self) -> CallSign:
        return call_sign_from_callable(self.func)


class ModuleOp(Op[typing.Any], abc.ABC):
    """
    A marker that the `Op` is an `nn.Module`.
    """

    @property
    @abc.abstractmethod
    def net(self) -> nn.Module:
        """
        The underlying `nn.Module`.
        """
        raise NotImplementedError


class ModuleThunkOp(CallOp[nn.Module], ModuleOp):
    """
    The `nn.Module` version of `CallOp`.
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
