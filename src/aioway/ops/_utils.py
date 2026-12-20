# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities shared by `Thunk`s."

from aioway._pytrees import tree_map_only

from .ops import Thunk

__all__ = [
    "exec_nested_ops",
]


def exec_nested_ops(tree):
    """
    Replace every `Thunk` in `tree` (at any depth) with its evaluated value.

    This uses `tree_map_only`, but ignore the decomposition on `Thunk`.
    """

    is_op = lambda obj: isinstance(obj, Thunk)
    return tree_map_only(Thunk, lambda op: op(), tree, is_leaf=is_op)
