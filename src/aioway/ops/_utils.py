# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities shared by `Thunk`s."

import functools as ft
from collections import abc as cabc

from aioway._pytrees import tree_map_only
from aioway.t import TSpec, float_tensor_tspec, int_tensor_tspec, tensor_tspec

from .ops import OpTSpecMismatch, Thunk

__all__ = [
    "require_op",
    "require_tensor_op",
    "require_float_op",
    "require_int_op",
    "exec_nested_ops",
]


def require_op(
    op: Thunk, tspec: TSpec, check: cabc.Callable[[Thunk], None] = lambda _: None
) -> None:
    """
    Check `op`'s tspec against `tspec`.

    A sub tspec is a match, `check` is then performed on `op`.
    A super tspec (e.g. `ANY`) may match, not known yet, so nothing is done.

    Raises:
        OpTSpecMismatch: if neither a sub tspec nor a super tspec.
    """

    actual = op.__tspec__

    # Checks are run if the tspec is what we wanted.
    if actual.is_sub(tspec):
        check(op)
        return

    # Super type is broader, give it a pass.
    if tspec.is_sub(actual):
        return

    raise OpTSpecMismatch(f"expected {tspec}, got {actual}")


require_tensor_op = ft.partial(require_op, tspec=tensor_tspec())
"Any tensor."

require_float_op = ft.partial(require_op, tspec=float_tensor_tspec())
"A float tensor."

require_int_op = ft.partial(require_op, tspec=int_tensor_tspec())
"An int tensor."


def exec_nested_ops(tree):
    """
    Replace every `Thunk` in `tree` (at any depth) with its evaluated value.

    This uses `tree_map_only`, but ignore the decomposition on `Thunk`.
    """

    is_op = lambda obj: isinstance(obj, Thunk)
    return tree_map_only(Thunk, lambda op: op(), tree, is_leaf=is_op)
