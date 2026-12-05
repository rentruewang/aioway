# Copyright (c) AIoWay Authors - All Rights Reserved

"The registry of tensor containers."

import tensordict as td
import torch

from aioway._pytrees import tree_all

__all__ = [
    "register_tensor_container",
    "is_tensor_container",
    "is_tensor_or_none_container",
]

_REGISTRY: set[type] = set()
"Types registered as tensor containers."


def register_tensor_container[T: type](cls: T) -> T:
    "Register `cls` as a tensor container. Usable as a decorator."

    _REGISTRY.add(cls)
    return cls


def is_tensor_container(obj: object) -> bool:
    """
    If `obj` is a tensor, a tensor collection (`TensorDict`, tensorclass),
    an instance of a registered type,
    or a pytree (e.g. `list`, `dict`) whose leaves are all tensors.
    """

    if isinstance(obj, torch.Tensor):
        return True

    if td.is_tensor_collection(obj):
        return True

    if isinstance(obj, tuple(_REGISTRY)):
        return True

    return tree_all(lambda x: isinstance(x, torch.Tensor), obj)


def is_tensor_or_none_container(obj: object) -> bool:
    """
    If `obj` is a tensor container, or a pytree whose leaves are tensors or `None`.
    `None` itself is not, it belongs to `UnitDomain`.
    """

    if obj is None:
        return False

    if is_tensor_container(obj):
        return True

    return tree_all(lambda x: x is None or isinstance(x, torch.Tensor), obj)
