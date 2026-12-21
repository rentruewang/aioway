# Copyright (c) AIoWay Authors - All Rights Reserved

"The LHS of a statement, e.g. `var = `, `return ` or none (effects)."

import typing

from aioway._utils import SeqRuleList, seq_rule_list
from aioway.ops.ops import EffectMixin, OpThunk, Thunk

lazy from .codes import VarName

__all__ = ["LHS_RULES", "LhsItem"]

LHS_RULES: SeqRuleList[LhsItem, str] = seq_rule_list()
"The LHS rules, tried in order. Register with `append` / `insert`."


class LhsItem(typing.NamedTuple):
    "The op to render the LHS for, with its context."

    thunk: Thunk
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    output: Thunk
    "The function's output."


@LHS_RULES.register(lambda it: it.thunk is it.output)
def _return(it: LhsItem) -> str:
    return "return "


# Effects return `None`, no LHS.
@LHS_RULES.register(
    lambda it: isinstance(it.thunk, OpThunk) and isinstance(it.thunk.op, EffectMixin)
)
def _effect(it: LhsItem) -> str:
    return ""


# Fallback, keep last.
@LHS_RULES.register(lambda _: True)
def _assignment(it: LhsItem) -> str:
    return it.vars.get_or_name(it.thunk) + " = "
