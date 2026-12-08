# Copyright (c) AIoWay Authors - All Rights Reserved

"The registry of tensor containers."

import tensordict as td
import torch

from aioway._pytrees import tree_all, tree_map

__all__ = [
    "register_tensor_container",
    "is_t_leaf",
    "t_map_leaves",
    "is_tensor_container",
    "is_tensor_or_none_container",
]

_REGISTRY: set[type] = set()
"Types registered as tensor containers."


def register_tensor_container[T: type](cls: T) -> T:
    "Register `cls` as a tensor container. Usable as a decorator."

    _REGISTRY.add(cls)
    return cls


def is_t_leaf(obj: object) -> bool:
    "A tensor, tensordict, tensorclass or registered `T*`: indexed directly, never decomposed."

    return (
        False
        or isinstance(obj, torch.Tensor)
        or td.is_tensor_collection(obj)
        or isinstance(obj, tuple(_REGISTRY))
    )


def t_map_leaves(fn, tree):
    "Apply `fn` to every `is_t_leaf` in `tree` (e.g. `t[i]`), keeping each one whole s.t. its `batch_size` stays right."

    return tree_map(lambda x: fn(x) if is_t_leaf(x) else x, tree, is_leaf=is_t_leaf)


def is_tensor_container(obj: object) -> bool:
    """
    If `obj` is a tensor, a tensor collection (`TensorDict`, tensorclass),
    an instance of a registered type,
    or a pytree (e.g. `list`, `dict`) whose leaves are all tensors.
    """

    if is_t_leaf(obj):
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
