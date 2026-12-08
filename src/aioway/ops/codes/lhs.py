# Copyright (c) AIoWay Authors - All Rights Reserved

"The LHS of a statement, e.g. `var = `, `return ` or none (effects)."

import typing

from aioway._utils import RegRuleList, reg_rule_list
from aioway.ops.ops import EffectOp, Op

lazy from .codes import VarName

__all__ = ["LHS_RULES", "LhsItem"]

LHS_RULES: RegRuleList[LhsItem, str] = reg_rule_list()
"The LHS rules, tried in order. Register with `append` / `insert`."


class LhsItem(typing.NamedTuple):
    "The op to render the LHS for, with its context."

    op: Op
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    output: Op
    "The function's output."


@LHS_RULES.register_adhoc(lambda it: it.op is it.output)
def _return(it: LhsItem) -> str:
    return "return "


# Effects return `None`, no LHS.
@LHS_RULES.register_adhoc(lambda it: isinstance(it.op, EffectOp))
def _effect(it: LhsItem) -> str:
    return ""


# Fallback, keep last.
@LHS_RULES.register_adhoc(lambda _: True)
def _assignment(it: LhsItem) -> str:
    return it.vars.get_or_name(it.op) + " = "
