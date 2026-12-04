# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import functools
import re
import types
import typing
from collections import abc as cabc

import tensordict as td

from aioway._utils import AdHocRule, RuleList, is_nn_type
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
    # Don't know what this is. Just use `__qualname__`.
    if (name := _FUNC_NAME_RULES(func)) is NotImplemented:
        return func.__qualname__

    return name


def camel_to_snake(name: str) -> str:
    return re.sub(_camel_case_regex(), "_", name).lower()


@functools.cache
def _camel_case_regex():
    return re.compile(r"(?<!^)(?=[A-Z])")


def _is_descriptor(func: cabc.Callable) -> bool:
    return func.__name__ == "__get__"


def _render_descriptor(func: cabc.Callable) -> str:
    assert isinstance(func, types.MethodType | types.MethodWrapperType), type(func)
    return repr(func.__self__)


def _render_op_overload(op: cabc.Callable) -> str:
    assert is_op_overload(op), op
    return f"torch.ops.{op.namespace}.{op.__name__}"


_FUNC_NAME_RULES: RuleList[cabc.Callable, str] = RuleList(
    [
        # Only descriptors use `__get__`, and we render the descriptor itself.
        AdHocRule(_is_descriptor, _render_descriptor),
        # It seems that there isn't an attribute that expose the name of the `OpOverload`,
        # so here we combine `namespace` (aten, prim, ...) and `__name__` (packet.type).
        AdHocRule(is_op_overload, _render_op_overload),
        # Just converting to `str` works.
        AdHocRule(is_op_overload_packet, lambda f: f"torch.ops.{f!s}"),
        AdHocRule(is_nn_type, lambda f: f"nn.{f.__name__}"),
        AdHocRule(is_torch_function, lambda f: f"torch.{f.__name__}"),
        AdHocRule(is_tensor_method, lambda f: f"torch.Tensor.{f.__name__}"),
    ]
)
"The rules `render_torch_func_name` tries in order."
