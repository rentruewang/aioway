# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

from torch import nn

from aioway._signs import SIGN_RULES, Sign
from aioway._utils import is_nn_type

from ._utils import exec_nested_ops
from .domains import Domain, NotNullDomain
from .ops import Op

__all__ = ["CallOp", "ModuleThunkOp", "ModuleOp", "NnModuleRule"]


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
    def sign(self) -> Sign:
        return Sign.from_callable(self.func)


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
    def sign(self) -> Sign:
        return NnModuleRule.from_nn_forward(self.func)

    @property
    def net(self) -> nn.Module:
        return self.func


class NnModuleRule:
    "The signature of an `nn.Module` instance is that of its `.forward`, excluding `self`."

    def handles(self, item: cabc.Callable, /) -> bool:
        return isinstance(item, nn.Module)

    def process(self, item: cabc.Callable, /) -> Sign:
        assert isinstance(item, nn.Module), item
        return self.from_nn_forward(item)

    @classmethod
    def from_nn_forward(cls, module: nn.Module | type[nn.Module]) -> Sign:
        """
        Get the signature of `.forward` function, excluding `self`,
        from type or instance of `nn.Module`.
        """

        if isinstance(module, nn.Module):
            module = type(module)

        if not is_nn_type(module):
            raise TypeError(f"{module=} should be a subclass of `nn.Module`.")

        return Sign.from_callable(module.forward).drop_first()

    @classmethod
    def from_nn_forward_untyped(cls, module: type[nn.Module]) -> Sign:
        "Parse the `nn.Module.forward` without `self` or type."

        return cls.from_nn_forward(module).strip_type()


_R = NnModuleRule()
SIGN_RULES.append(_R.handles, _R.process)
