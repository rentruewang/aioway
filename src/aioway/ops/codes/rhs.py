# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The RHS of a statement, an expression, e.g. `torch.add(a, b)`.

A statement and the `return` only differ by the LHS, `var = <rhs>` vs `return <rhs>`,
so these only render the RHS, no special case per op kind.
"""

import typing

from aioway._pytrees import tree_map_only
from aioway._utils import SeqRuleList, render_fcall, seq_rule_list
from aioway.ops.effects import BackwardThunk, ClipGradNormThunk, StepThunk
from aioway.ops.funcs import is_func_input_thunk
from aioway.ops.gathers import DictGatherOp, TupleGatherOp
from aioway.ops.ops import EffectMixin, OpThunk, Thunk
from aioway.ops.thunks import CallOp, CallThunk, ModuleCallThunk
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
    assert isinstance(it.op, CallThunk | OpThunk)
    args = tree_map_only(Thunk, it.vars.__getitem__, it.op.args)
    kwargs = tree_map_only(Thunk, it.vars.__getitem__, it.op.kwargs)
    return render_fcall(func_name, *args, **kwargs)


def _applies(op: Thunk, typ: type) -> bool:
    "Whether `op` applies an `Op` of `typ`."
    return isinstance(op, OpThunk) and isinstance(op.op, typ)


def _is_module_op(it: RhsItem) -> bool:
    return isinstance(it.op, ModuleCallThunk) and it.members is not None


# Modules first, `ModuleCallThunk` is a `CallThunk`.
@RHS_RULES.register(_is_module_op)
def _module_rhs(it: RhsItem) -> str:
    "`self.<module>(...)`."
    assert isinstance(it.op, ModuleCallThunk) and it.members is not None
    return _fcall("self." + it.members.get_or_name(it.op.net), it)


@RHS_RULES.register(lambda it: isinstance(it.op, CallThunk))
def _call_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(it.op, CallThunk)
    return _fcall(render_torch_func_name(it.op.func), it)


@RHS_RULES.register(lambda it: _applies(it.op, CallOp))
def _call_op_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(it.op, OpThunk) and isinstance(it.op.op, CallOp)
    return _fcall(render_torch_func_name(it.op.op.func), it)


def _ref(op: Thunk, it: RhsItem) -> str:
    "The name of `op`, effects are `None` (no LHS, so not named)."
    return "None" if isinstance(op, EffectMixin) else it.vars[op]


@RHS_RULES.register(lambda it: _applies(it.op, TupleGatherOp))
def _tuple_gather_rhs(it: RhsItem) -> str:
    "`(a, b, ...)`."
    assert isinstance(it.op, OpThunk)
    names = [_ref(o, it) for o in it.op.args]
    return "(" + ", ".join(names) + ("," if len(names) == 1 else "") + ")"


@RHS_RULES.register(lambda it: _applies(it.op, DictGatherOp))
def _dict_gather_rhs(it: RhsItem) -> str:
    "`frozendict(a=a, b=b, ...)`."
    assert isinstance(it.op, OpThunk)
    names = {k: _ref(v, it) for k, v in it.op.kwargs.items()}
    return render_fcall("frozendict", **names)


def _is_input(it: RhsItem) -> bool:
    return is_func_input_thunk(it.op)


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

    return isinstance(it.op, typ) and it.members is not None


# Effects, the specific ones (need `self`) first, then the generic fallback.
@RHS_RULES.register(lambda it: _has_members(it, BackwardThunk))
def _backward_rhs(it: RhsItem) -> str:
    "`self.<module>.zero_grad(); loss.backward()`."
    assert isinstance(it.op, BackwardThunk) and it.members is not None
    module = it.members.get_or_name(it.op.module)
    return f"self.{module}.zero_grad(); {it.vars[it.op.loss]}.backward()"


@RHS_RULES.register(lambda it: _has_members(it, ClipGradNormThunk))
def _clip_rhs(it: RhsItem) -> str:
    "`nn.utils.clip_grad_norm_(self.<module>.parameters(), max_norm)`."
    assert isinstance(it.op, ClipGradNormThunk) and it.members is not None
    module = it.members.get_or_name(it.op.module)
    return f"nn.utils.clip_grad_norm_(self.{module}.parameters(), {it.op.max_norm})"


@RHS_RULES.register(lambda it: _has_members(it, StepThunk))
def _step_rhs(it: RhsItem) -> str:
    "`self.<optimizer>.step()`."
    assert isinstance(it.op, StepThunk) and it.members is not None
    return f"self.{it.members.get_or_name(it.op.optimizer)}.step()"


@RHS_RULES.register(lambda it: isinstance(it.op, EffectMixin))
def _effect_rhs(it: RhsItem) -> str:
    "Generic fallback, `<type>(deps...)`, e.g. `trainstepop(loss)`."
    deps = [_ref(d, it) for d in it.op.__deps__]
    return render_fcall(type(it.op).__name__.lower(), *deps)
