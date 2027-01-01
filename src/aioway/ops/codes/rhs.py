# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The RHS of a statement, an expression, e.g. `torch.add(a, b)`.

A statement and the `return` only differ by the LHS, `var = <rhs>` vs `return <rhs>`,
so these only render the RHS, no special case per op kind.
"""

import typing

import torch

from aioway._pytrees import tree_map_only
from aioway._utils import SeqRuleList, render_fcall, seq_rule_list
from aioway.ops.calls import CallOp, ModuleOp, module_op_of
from aioway.ops.effects import BackwardOp, ClipGradNormOp, StepOp
from aioway.ops.funcs import Func, is_func_input_thunk
from aioway.ops.gathers import DictGatherOp, TupleGatherOp
from aioway.ops.ops import EffectMixin, ValueOp
from aioway.ops.thunks import Thunk
from aioway.t import render_torch_func_name

lazy from .codes import VarName

__all__ = ["RHS_RULES", "RhsItem"]

RHS_RULES: SeqRuleList[RhsItem, str] = seq_rule_list()
"The RHS rules, tried in order. Register with `append` / `insert`."


class RhsItem(typing.NamedTuple):
    "The op to render the RHS for, with its context."

    thunk: Thunk
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    members: VarName | None
    "The `self.<name>` manager for modules, `None` if there is no `self`."


def _fcall(func_name: str, it: RhsItem) -> str:
    "`func(...)`, for ops that are a single call."
    args = tree_map_only(Thunk, it.vars.__getitem__, it.thunk.args)
    kwargs = tree_map_only(Thunk, it.vars.__getitem__, it.thunk.kwargs)
    return render_fcall(func_name, *args, **kwargs)


def _applies(thunk: Thunk, typ: type) -> bool:
    "Whether `thunk` applies an `Op` of `typ`."
    return isinstance(thunk.op, typ)


def _is_module_op(it: RhsItem) -> bool:
    return _applies(it.thunk, ModuleOp) and it.members is not None


# Modules first, `ModuleOp` is a `CallOp`.
@RHS_RULES.register(_is_module_op)
def _module_rhs(it: RhsItem) -> str:
    "`self.<module>(...)`."
    assert it.members is not None
    return _fcall("self." + it.members.get_or_name(module_op_of(it.thunk).func), it)


@RHS_RULES.register(lambda it: _applies(it.thunk, CallOp))
def _call_rhs(it: RhsItem) -> str:
    "`torch.func(...)`."
    assert isinstance(it.thunk.op, CallOp)
    return _fcall(render_torch_func_name(it.thunk.op.func), it)


@RHS_RULES.register(lambda it: _applies(it.thunk, Func))
def _func_rhs(it: RhsItem) -> str:
    "`self.<func>(...)`, or `<func>(...)` if there is no `self`."
    assert isinstance(it.thunk.op, Func)

    if it.members is None:
        return _fcall(it.thunk.op.__name__, it)
    else:
        return _fcall("self." + it.members.get_or_name(it.thunk.op), it)


@RHS_RULES.register(lambda it: _applies(it.thunk, ValueOp))
def _value_rhs(it: RhsItem) -> str:
    "The value's `repr`. Tensors only show their shape and dtype."
    [value] = it.thunk.args

    if isinstance(value, torch.Tensor):
        return f"torch.tensor(..., shape={tuple(value.shape)}, dtype={value.dtype})"

    return repr(value)


def _ref(thunk: Thunk, it: RhsItem) -> str:
    "The name of `thunk`, effects are `None` (no LHS, so not named)."
    return "None" if _applies(thunk, EffectMixin) else it.vars[thunk]


@RHS_RULES.register(lambda it: _applies(it.thunk, TupleGatherOp))
def _tuple_gather_rhs(it: RhsItem) -> str:
    "`(a, b, ...)`."
    names = [_ref(o, it) for o in it.thunk.args]
    return "(" + ", ".join(names) + ("," if len(names) == 1 else "") + ")"


@RHS_RULES.register(lambda it: _applies(it.thunk, DictGatherOp))
def _dict_gather_rhs(it: RhsItem) -> str:
    "`frozendict(a=a, b=b, ...)`."
    names = {k: _ref(v, it) for k, v in it.thunk.kwargs.items()}
    return render_fcall("frozendict", **names)


def _is_input(it: RhsItem) -> bool:
    return is_func_input_thunk(it.thunk)


# E.g. the output is an input.
@RHS_RULES.register(_is_input)
def _input_rhs(it: RhsItem) -> str:
    return it.vars[it.thunk]


def _has_members(it: RhsItem, typ: type) -> bool:
    """
    Whether `it.op` is `typ`, and the `self.<member>` manager is available.

    Effects reference objects that are not values (e.g. output of a function).

    For instance, `.zero_grad()` needs an optimizer, which cannot be stored in `vars`.
    So here we check for presence of `.members` because it's the only other way
    for us to access local scope that are not varaibles, for now.
    """

    return _applies(it.thunk, typ) and it.members is not None


# Effects, the specific ones (need `self`) first, then the generic fallback.
@RHS_RULES.register(lambda it: _applies(it.thunk, BackwardOp))
def _backward_rhs(it: RhsItem) -> str:
    "`loss.backward()`."
    [loss] = it.thunk.args
    return f"{it.vars[loss]}.backward()"


@RHS_RULES.register(lambda it: _has_members(it, ClipGradNormOp))
def _clip_rhs(it: RhsItem) -> str:
    "`nn.utils.clip_grad_norm_(<self.optimizer params>, max_norm)`."
    assert isinstance(it.thunk.op, ClipGradNormOp)
    assert it.members is not None
    clip = it.thunk.op
    opt = it.members.get_or_name(clip.optimizer)
    params = f'[p for g in self.{opt}.param_groups for p in g["params"]]'
    return f"nn.utils.clip_grad_norm_({params}, {clip.max_norm})"


@RHS_RULES.register(lambda it: _has_members(it, StepOp))
def _step_rhs(it: RhsItem) -> str:
    "`self.<optimizer>.step(); self.<optimizer>.zero_grad()`."
    assert isinstance(it.thunk.op, StepOp)
    assert it.members is not None
    opt = it.members.get_or_name(it.thunk.op.optimizer)
    return f"self.{opt}.step(); self.{opt}.zero_grad()"


@RHS_RULES.register(lambda it: _applies(it.thunk, EffectMixin))
def _effect_rhs(it: RhsItem) -> str:
    "Generic fallback, `<type>(deps...)`, e.g. `trainstepop(loss)`."
    deps = [_ref(d, it) for d in it.thunk.__deps__]
    return render_fcall(type(it.thunk.op).__name__.lower(), *deps)


# Fallback, keep last. Any `Op` is a module.
@RHS_RULES.register(lambda it: it.members is not None)
def _op_rhs(it: RhsItem) -> str:
    "`self.<op>(...)`."
    assert it.members is not None
    return _fcall("self." + it.members.get_or_name(it.thunk.op), it)
