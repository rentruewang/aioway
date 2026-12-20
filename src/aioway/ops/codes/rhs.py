# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The RHS of a statement, an expression, e.g. `torch.add(a, b)`.

A statement and the `return` only differ by the LHS, `var = <rhs>` vs `return <rhs>`,
so these only render the RHS, no special case per op kind.
"""

import typing

from aioway._pytrees import tree_map_only
from aioway._utils import SeqRuleList, render_fcall, seq_rule_list
from aioway.ops.effects import BackwardOp, ClipGradNormOp, StepOp
from aioway.ops.funcs import FuncInputOp
from aioway.ops.gathers import GatherOp
from aioway.ops.ops import EffectMixin, Thunk
from aioway.ops.thunks import CallOp, ModuleCallOp
from aioway.t import render_torch_func_name

lazy from .codes import VarName

__all__ = ["RHS_RULES", "RhsItem"]

RHS_RULES: SeqRuleList[RhsItem, str] = seq_rule_list()
"The RHS rules, tried in order. Register with `append` / `insert`."


class RhsItem(typing.NamedTuple):
    "The op to render the RHS for, with its context."

    op: Thunk
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    members: VarName | None
    "The `self.<name>` manager for modules, `None` if there is no `self`."


def _fcall(func_name: str, it: RhsItem) -> str:
    "`func(...)`, for ops that are a single call."
    args = tree_map_only(Thunk, it.vars.__getitem__, it.op.args)
    kwargs = tree_map_only(Thunk, it.vars.__getitem__, it.op.kwargs)
    return render_fcall(func_name, *args, **kwargs)


def _is_module_op(it: RhsItem) -> bool:
    return isinstance(it.op.op, ModuleCallOp) and it.members is not None


# Modules first.
@RHS_RULES.register(_is_module_op)
def _module_rhs(it: RhsItem) -> str:
    "`self.<module>(...)`."
    assert isinstance(op := it.op.op, ModuleCallOp) and it.members is not None
    return _fcall("self." + it.members.get_or_name(op.module), it)


@RHS_RULES.register(lambda it: isinstance(it.op.op, CallOp))
def _call_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(op := it.op.op, CallOp)
    return _fcall(render_torch_func_name(op.func), it)


def _ref(op: Thunk, it: RhsItem) -> str:
    "The name of `op`, effects are `None` (no LHS, so not named)."
    return "None" if isinstance(op.op, EffectMixin) else it.vars[op]


@RHS_RULES.register(lambda it: isinstance(it.op.op, GatherOp))
def _gather_rhs(it: RhsItem) -> str:
    "`(a, b, ...)`."
    names = [_ref(o, it) for o in it.op.args]
    return "(" + ", ".join(names) + ("," if len(names) == 1 else "") + ")"


def _is_input(it: RhsItem) -> bool:
    return isinstance(it.op.op, FuncInputOp)


# E.g. the output is an input.
@RHS_RULES.register(_is_input)
def _input_rhs(it: RhsItem) -> str:
    return it.vars[it.op]


def _has_members(it: RhsItem, typ: type) -> bool:
    """
    Whether `it.op` is `typ`, and the `self.<member>` manager is available.

    Effects reference objects that are not values (e.g. output of a function).

    For instance, `.zero_grad()` needs an optimizer, which cannot be stored in `vars`.
    So here we check for presence of `.members` because it's the only other way
    for us to access local scope that are not varaibles, for now.
    """

    return isinstance(it.op.op, typ) and it.members is not None


# Effects, the specific ones (need `self`) first, then the generic fallback.
@RHS_RULES.register(lambda it: _has_members(it, BackwardOp))
def _backward_rhs(it: RhsItem) -> str:
    "`self.<module>.zero_grad(); loss.backward()`."
    assert isinstance(op := it.op.op, BackwardOp) and it.members is not None
    module = it.members.get_or_name(op.module)
    (loss,) = it.op.args
    return f"self.{module}.zero_grad(); {it.vars[loss]}.backward()"


@RHS_RULES.register(lambda it: _has_members(it, ClipGradNormOp))
def _clip_rhs(it: RhsItem) -> str:
    "`nn.utils.clip_grad_norm_(self.<module>.parameters(), max_norm)`."
    assert isinstance(op := it.op.op, ClipGradNormOp) and it.members is not None
    module = it.members.get_or_name(op.module)
    return f"nn.utils.clip_grad_norm_(self.{module}.parameters(), {op.max_norm})"


@RHS_RULES.register(lambda it: _has_members(it, StepOp))
def _step_rhs(it: RhsItem) -> str:
    "`self.<optimizer>.step()`."
    assert isinstance(op := it.op.op, StepOp) and it.members is not None
    return f"self.{it.members.get_or_name(op.optimizer)}.step()"


@RHS_RULES.register(lambda it: isinstance(it.op.op, EffectMixin))
def _effect_rhs(it: RhsItem) -> str:
    "Generic fallback, `<type>(deps...)`, e.g. `trainstepop(loss)`."
    deps = [_ref(d, it) for d in it.op.__deps__]
    return render_fcall(type(it.op.op).__name__.lower(), *deps)
