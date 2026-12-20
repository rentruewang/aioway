# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities shared by `Thunk`s."

import dataclasses as dcls
import typing

import torch
from torch import nn

from aioway._pytrees import tree_flatten, tree_map_only
from aioway._utils import UnhashableKey

from .ops import Thunk

__all__ = [
    "ModuleKey",
    "exec_nested_ops",
    "module_config",
    "module_eq",
    "module_hash",
]

_MODULE_INTERNALS = frozenset(vars(nn.Module()))
"Attributes `nn.Module.__init__` sets (`training`, hooks, registries)."


def exec_nested_ops(tree):
    """
    Replace every `Thunk` in `tree` (at any depth) with its evaluated value.

    This uses `tree_map_only`, but ignore the decomposition on `Thunk`.
    """

    is_op = lambda obj: isinstance(obj, Thunk)
    return tree_map_only(Thunk, lambda op: op(), tree, is_leaf=is_op)


# Module utilities ====


def module_config(module: nn.Module) -> dict[str, typing.Any]:
    "Attributes the subclass sets, e.g. `Dropout.p`."

    return {k: v for k, v in vars(module).items() if k not in _MODULE_INTERNALS}


def module_eq(a: nn.Module, b: nn.Module) -> bool:
    """
    Same type, same params / buffers (by identity), same config,
    and children equal by recursion.
    """

    if a is b:
        return True

    if type(a) is not type(b):
        return False

    # Identity first, cheap and usually decides.
    if _tensor_ids(a) != _tensor_ids(b):
        return False

    if _config_key(a) != _config_key(b):
        return False

    ca = dict(a.named_children())
    cb = dict(b.named_children())
    return ca.keys() == cb.keys() and all(module_eq(ca[k], cb[k]) for k in ca)


def module_hash(module: nn.Module) -> int:
    "Consistent with `module_eq`. Unhashable config hashes by type."

    config = tuple(map(_try_hash, _config_key(module)))
    children = tuple((k, module_hash(c)) for k, c in module.named_children())
    return hash((type(module), _tensor_ids(module), config, children))


@dcls.dataclass(frozen=True, slots=True, eq=False)
class ModuleKey:
    "Wraps an `nn.Module` to be hashed and compared with `module_eq`."

    module: nn.Module

    def __hash__(self) -> int:
        return module_hash(self.module)

    def __eq__(self, other) -> bool:
        return isinstance(other, ModuleKey) and module_eq(self.module, other.module)


def _tensor_ids(module: nn.Module) -> tuple[tuple[str, int], ...]:
    def tensors():
        yield from module.named_parameters(recurse=False)
        yield from module.named_buffers(recurse=False)

    return tuple((k, id(v)) for k, v in tensors())


def _config_key(module: nn.Module) -> tuple[typing.Any, ...]:
    # Flattened, s.t. tensors (also in tensordicts) compare by identity.
    leaves, spec = tree_flatten(module_config(module))
    wrapped = (UnhashableKey(l) if isinstance(l, torch.Tensor) else l for l in leaves)
    return (spec, *wrapped)


def _try_hash(obj: typing.Any) -> int:
    try:
        return hash(obj)
    except TypeError:
        return hash(type(obj))
