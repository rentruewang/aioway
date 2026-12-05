# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The RHS of a statement, an expression, e.g. `torch.add(a, b)`.

A statement and the `return` only differ by the LHS, `var = <rhs>` vs `return <rhs>`,
so these only render the RHS, no special case per op kind.
"""

import typing

from aioway._pytrees import tree_map_only
from aioway._utils import AdHocRule, RuleList, render_fcall
from aioway.ops.funcs import FuncInputOp
from aioway.ops.gathers import GatherOp
from aioway.ops.ops import EffectOp, Op
from aioway.ops.thunks import CallOp, ModuleThunkOp
from aioway.t import render_torch_func_name

lazy from .codes import VarName

__all__ = ["RHS_RULES", "RhsItem"]

RHS_RULES: RuleList[RhsItem, str] = RuleList()
"The RHS rules, tried in order. Register with `append` / `insert`."


class RhsItem(typing.NamedTuple):
    "The op to render the RHS for, with its context."

    op: Op
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    modules: VarName | None
    "The `self.<name>` manager for modules, `None` if there is no `self`."


def _fcall(func_name: str, it: RhsItem) -> str:
    "`func(...)`, for ops that are a single call."
    assert isinstance(it.op, CallOp)
    args = tree_map_only(Op, it.vars.__getitem__, it.op.args)
    kwargs = tree_map_only(Op, it.vars.__getitem__, it.op.kwargs)
    return render_fcall(func_name, *args, **kwargs)


def _is_module_op(it: RhsItem) -> bool:
    return isinstance(it.op, ModuleThunkOp) and it.modules is not None


def _module_rhs(it: RhsItem) -> str:
    "`self.<module>(...)`."
    assert isinstance(it.op, ModuleThunkOp) and it.modules is not None
    return _fcall("self." + it.modules.get_or_name(it.op.net), it)


def _call_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(it.op, CallOp)
    return _fcall(render_torch_func_name(it.op.func), it)


def _gather_rhs(it: RhsItem) -> str:
    "`(a, b, ...)`, effects are `None` (no LHS, so not named)."
    assert isinstance(it.op, GatherOp)
    names = ["None" if isinstance(o, EffectOp) else it.vars[o] for o in it.op.ops]
    return "(" + ", ".join(names) + ("," if len(names) == 1 else "") + ")"


def _is_input(it: RhsItem) -> bool:
    return isinstance(it.op, FuncInputOp)


# Registering ====

# Modules first, `ModuleThunkOp` is a `CallOp`.
RHS_RULES.append(AdHocRule(_is_module_op, _module_rhs))


RHS_RULES.append(AdHocRule(lambda it: isinstance(it.op, CallOp), _call_rhs))


RHS_RULES.append(AdHocRule(lambda it: isinstance(it.op, GatherOp), _gather_rhs))

# E.g. the output is an input.
RHS_RULES.append(AdHocRule(_is_input, lambda it: it.vars[it.op]))
