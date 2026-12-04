# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import functools
import re
import types
import typing
from collections import abc as cabc

import tensordict as td
from torch import nn

from aioway._utils import Rule
from aioway.t.guards import (
    is_op_overload_packet,
    is_tensor_method,
    is_torch_function,
)

from .guards import is_op_overload

__all__ = ["tcol_to_tdict", "render_torch_func_name", "camel_to_snake"]


def tcol_to_tdict(item) -> td.TensorDict:
    "Convert from tensor collection to `TensorDict`."

    if not td.is_tensor_collection(item):
        raise ValueError("Not tensor collection.")

    if isinstance(item, td.TensorDict):
        return item

    assert dcls.is_dataclass(item)
    attrs = dcls.asdict(item)
    result = td.from_dict(attrs)
    assert isinstance(result, td.TensorDict)
    return result


def render_torch_func_name(func: cabc.Callable[..., typing.Any]) -> str:
    for rule in _FUNC_NAME_RULES:
        if rule.handles(func):
            return rule(func)

    # Don't know what this is. Just use `__qualname__`.
    return func.__qualname__


def camel_to_snake(name: str) -> str:
    return re.sub(_camel_case_regex(), "_", name).lower()


@functools.cache
def _camel_case_regex():
    return re.compile(r"(?<!^)(?=[A-Z])")


class _DescriptorName(Rule[cabc.Callable, str]):
    "Only descriptors use `__get__`, and we render the descriptor itself."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        assert isinstance(item, types.MethodType | types.MethodWrapperType), type(item)
        return repr(item.__self__)

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return item.__name__ == "__get__"


class _OpOverloadName(Rule[cabc.Callable, str]):
    """
    It seems that there isn't an attribute that expose the name of the `OpOverload`,
    so here we combine `namespace` (aten, prim, ...) and `__name__` (packet.type).
    """

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        assert is_op_overload(item), item
        return f"torch.ops.{item.namespace}.{item.__name__}"

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_op_overload(item)


class _OpOverloadPacketName(Rule[cabc.Callable, str]):
    "Just converting to `str` works."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        return f"torch.ops.{item!s}"

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_op_overload_packet(item)


class _NnTypeName(Rule[cabc.Callable, str]):
    "`nn.Module` types."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        return f"nn.{item.__name__}"

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return isinstance(item, type) and issubclass(item, nn.Module)


class _TorchFuncName(Rule[cabc.Callable, str]):
    "`torch.*`."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        return f"torch.{item.__name__}"

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_torch_function(item)


class _TensorMethodName(Rule[cabc.Callable, str]):
    "`torch.Tensor.*`."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> str:
        return f"torch.Tensor.{item.__name__}"

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_tensor_method(item)


class _FuncNameRules(typing.NamedTuple):
    "The rules `render_torch_func_name` tries in order."

    descriptor: _DescriptorName = _DescriptorName()
    op_overload: _OpOverloadName = _OpOverloadName()
    op_overload_packet: _OpOverloadPacketName = _OpOverloadPacketName()
    nn_type: _NnTypeName = _NnTypeName()
    torch_func: _TorchFuncName = _TorchFuncName()
    tensor_method: _TensorMethodName = _TensorMethodName()


_FUNC_NAME_RULES = _FuncNameRules()
