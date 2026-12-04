# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import re
import typing
from collections import abc as cabc

import torch
from torch import _ops

__all__ = [
    "HasParam",
    "TensorFilter",
    "is_leaf_has_grad",
    "filter_tensor_off",
    "is_float_tensor",
    "is_int_tensor",
    "is_bool_tensor",
    "is_op_overload",
    "is_op_overload_packet",
    "is_aten_op",
    "is_core_aten_op",
    "is_prim_op",
    "is_torchvision_op",
    "is_torchcodec_op",
    "is_torch_function",
    "is_tensor_method",
]

_ATEN_OPS = re.compile("aten::.+")
_PRIM_OPS = re.compile("prim::.+")
_TORCHVISION_OPS = re.compile("image::.+")
_TORCHCODEC_OPS = re.compile("torchcodec_ns::.+")


class TensorFilter(typing.Protocol):
    def __call__(self, tensor: torch.Tensor, /) -> bool: ...


def is_leaf_has_grad(t: torch.Tensor) -> bool:
    return t.is_leaf and t.requires_grad


def filter_tensor_off(_: torch.Tensor):
    return True


def is_float_tensor(t: torch.Tensor) -> bool:
    return t.dtype.is_floating_point


def is_int_tensor(t: torch.Tensor) -> bool:
    return not is_float_tensor(t) and not is_bool_tensor(t)


def is_bool_tensor(t: torch.Tensor) -> bool:
    return t.dtype == torch.bool


def is_sparse_tensor(t: torch.Tensor) -> bool:
    return t.is_sparse


def is_torch_function(obj) -> bool:
    "Check if it's `torch.*`."

    if not callable(obj):
        return False

    try:
        name = obj.__name__
    except AttributeError:
        return False

    return getattr(torch, name, NotImplemented) is obj


def is_tensor_method(method) -> bool:
    "Check if it's `torch.Tensor.*`."
    return callable(method) and getattr(torch.Tensor, method.__name__, None) is method


def is_op_overload(op) -> typing.TypeIs[_ops.OpOverload]:
    "Check if something is a `torch._ops.OpOverload`."
    return isinstance(op, _ops.OpOverload)


def is_op_overload_packet(op) -> typing.TypeIs[_ops.OpOverloadPacket]:
    "Check if something is a `torch._ops.OpOverloadPacket`."
    return isinstance(op, _ops.OpOverloadPacket)


def is_aten_op(op) -> bool:
    "Check if it's `torch.ops.*` and if its an aten op."
    return is_op_overload(op) and _dispatch_name(op, _ATEN_OPS)


def is_core_aten_op(op) -> bool:
    "Check if it's a core aten op (tagged `torch.Tag.core`)."
    return is_op_overload(op) and torch.Tag.core in op.tags


def is_prim_op(op) -> bool:
    "Check if it's `torch.ops.*` and if its a prim op."
    return is_op_overload(op) and _dispatch_name(op, _PRIM_OPS)


def is_torchvision_op(op: _ops.OpOverload) -> bool:
    return _dispatch_name(op, _TORCHVISION_OPS)


def is_torchcodec_op(op: _ops.OpOverload) -> bool:
    return _dispatch_name(op, _TORCHCODEC_OPS)


def _dispatch_name(op: _ops.OpOverload, regex: re.Pattern[str]) -> bool:
    return bool(regex.fullmatch(op.name()))


class HasParam(abc.ABC):
    """
    `HasParam` is a mixin that requires you to implement `tensors`,
    providing `parameters(select)` which iterates over the tensors and filter them.
    """

    def parameters(
        self, select: TensorFilter = filter_tensor_off, /
    ) -> cabc.Generator[torch.Tensor]:
        """
        Calls `.tensors()` and then use `select` to iterate over the tensors.
        """

        for tensor in self.tensors():
            if select(tensor):
                yield tensor

    @abc.abstractmethod
    def tensors(self) -> cabc.Iterator[torch.Tensor]:
        """
        All the tensors that this `HasParam` uses.
        """

        raise NotImplementedError
