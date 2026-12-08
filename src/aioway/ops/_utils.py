# Copyright (c) AIoWay Authors - All Rights Reserved

"Utilities shared by `Op`s."

import functools as ft
from collections import abc as cabc

from aioway._pytrees import tree_map_only
from aioway.t import Domain, float_tensor_domain, int_tensor_domain, tensor_domain

from .ops import Op, OpDomainMismatch

__all__ = [
    "require_op",
    "require_tensor_op",
    "require_float_op",
    "require_int_op",
    "exec_nested_ops",
]


def require_op(
    op: Op, domain: Domain, check: cabc.Callable[[Op], None] = lambda _: None
) -> None:
    """
    Check `op`'s domain against `domain`.

    A sub domain is a match, `check` is then performed on `op`.
    A super domain (e.g. `ANY`) may match, not known yet, so nothing is done.

    Raises:
        OpDomainMismatch: if neither a sub domain nor a super domain.
    """

    actual = op.__domain__

    # Checks are run if the domain is what we wanted.
    if actual.is_sub(domain):
        check(op)
        return

    # Super type is broader, give it a pass.
    if domain.is_sub(actual):
        return

    raise OpDomainMismatch(f"expected {domain}, got {actual}")


require_tensor_op = ft.partial(require_op, domain=tensor_domain())
"Any tensor."

require_float_op = ft.partial(require_op, domain=float_tensor_domain())
"A float tensor."

require_int_op = ft.partial(require_op, domain=int_tensor_domain())
"An int tensor."


def exec_nested_ops(tree):
    """
    Replace every `Op` in `tree` (at any depth) with its evaluated value.

    This uses `tree_map_only`, but ignore the decomposition on `Op`.
    """

    is_op = lambda obj: isinstance(obj, Op)
    return tree_map_only(Op, lambda op: op(), tree, is_leaf=is_op)
