# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The RHS of a statement, an expression, e.g. `torch.add(a, b)`.

A statement and the `return` only differ by the LHS, `var = <rhs>` vs `return <rhs>`,
so these only render the RHS, no special case per op kind.
"""

import typing

from aioway._pytrees import tree_map_only
from aioway._utils import RuleList, render_fcall
from aioway.ops.effects import BackwardOp, ClipGradNormOp, StepOp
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

    members: VarName | None
    "The `self.<name>` manager for modules, `None` if there is no `self`."


def _fcall(func_name: str, it: RhsItem) -> str:
    "`func(...)`, for ops that are a single call."
    assert isinstance(it.op, CallOp)
    args = tree_map_only(Op, it.vars.__getitem__, it.op.args)
    kwargs = tree_map_only(Op, it.vars.__getitem__, it.op.kwargs)
    return render_fcall(func_name, *args, **kwargs)


def _is_module_op(it: RhsItem) -> bool:
    return isinstance(it.op, ModuleThunkOp) and it.members is not None


def _module_rhs(it: RhsItem) -> str:
    "`self.<module>(...)`."
    assert isinstance(it.op, ModuleThunkOp) and it.members is not None
    return _fcall("self." + it.members.get_or_name(it.op.net), it)


def _call_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(it.op, CallOp)
    return _fcall(render_torch_func_name(it.op.func), it)


def _ref(op: Op, it: RhsItem) -> str:
    "The name of `op`, effects are `None` (no LHS, so not named)."
    return "None" if isinstance(op, EffectOp) else it.vars[op]


def _gather_rhs(it: RhsItem) -> str:
    "`(a, b, ...)`."
    assert isinstance(it.op, GatherOp)
    names = [_ref(o, it) for o in it.op.ops]
    return "(" + ", ".join(names) + ("," if len(names) == 1 else "") + ")"


def _has_members(it: RhsItem, typ: type) -> bool:
    """
    Whether `it.op` is `typ`, and the `self.<member>` manager is available.

    Effects reference objects that are not values (e.g. output of a function).

    For instance, `.zero_grad()` needs an optimizer, which cannot be stored in `vars`.

    So here we check

    so they can't be named by `vars`, but are rendered as `self.<member>`.
    In a plain function (no `self`, `members` is `None`), skip to the generic fallback.
    """

    return isinstance(it.op, typ) and it.members is not None


def _backward_rhs(it: RhsItem) -> str:
    "`self.<module>.zero_grad(); loss.backward()`."
    assert isinstance(it.op, BackwardOp) and it.members is not None
    module = it.members.get_or_name(it.op.module)
    return f"self.{module}.zero_grad(); {it.vars[it.op.loss]}.backward()"


def _clip_rhs(it: RhsItem) -> str:
    "`nn.utils.clip_grad_norm_(self.<module>.parameters(), max_norm)`."
    assert isinstance(it.op, ClipGradNormOp) and it.members is not None
    module = it.members.get_or_name(it.op.module)
    return f"nn.utils.clip_grad_norm_(self.{module}.parameters(), {it.op.max_norm})"


def _step_rhs(it: RhsItem) -> str:
    "`self.<optimizer>.step()`."
    assert isinstance(it.op, StepOp) and it.members is not None
    return f"self.{it.members.get_or_name(it.op.optimizer)}.step()"


def _effect_rhs(it: RhsItem) -> str:
    "Generic fallback, `<type>(deps...)`, e.g. `trainstepop(loss)`."
    deps = [_ref(d, it) for d in it.op.__deps__]
    return render_fcall(type(it.op).__name__.lower(), *deps)


def _is_input(it: RhsItem) -> bool:
    return isinstance(it.op, FuncInputOp)


# Registering ====

# Modules first, `ModuleThunkOp` is a `CallOp`.
RHS_RULES.adhoc(_is_module_op, _module_rhs)


RHS_RULES.adhoc(lambda it: isinstance(it.op, CallOp), _call_rhs)


RHS_RULES.adhoc(lambda it: isinstance(it.op, GatherOp), _gather_rhs)

# E.g. the output is an input.
RHS_RULES.adhoc(_is_input, lambda it: it.vars[it.op])

# Effects, the specific ones (need `self`) first, then the generic fallback.
RHS_RULES.adhoc(lambda it: _has_members(it, BackwardOp), _backward_rhs)
RHS_RULES.adhoc(lambda it: _has_members(it, ClipGradNormOp), _clip_rhs)
RHS_RULES.adhoc(lambda it: _has_members(it, StepOp), _step_rhs)
RHS_RULES.adhoc(lambda it: isinstance(it.op, EffectOp), _effect_rhs)
