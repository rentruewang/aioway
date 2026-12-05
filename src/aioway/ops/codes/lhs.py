# Copyright (c) AIoWay Authors - All Rights Reserved

"The LHS of a statement, e.g. `var = `, `return ` or none (effects)."

import typing

from aioway._utils import AdHocRule, RuleList
from aioway.ops.ops import EffectOp, Op

lazy from .codes import VarName

__all__ = ["LHS_RULES", "LhsItem"]

LHS_RULES: RuleList[LhsItem, str] = RuleList()
"The LHS rules, tried in order. Register with `append` / `insert`."


class LhsItem(typing.NamedTuple):
    "The op to render the LHS for, with its context."

    op: Op
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    output: Op
    "The function's output."


def _assignment(it: LhsItem) -> str:
    return it.vars.get_or_name(it.op) + " = "


# Registering ====


LHS_RULES.append(AdHocRule(lambda it: it.op is it.output, lambda _: "return "))

# Effects return `None`, no LHS.
LHS_RULES.append(AdHocRule(lambda it: isinstance(it.op, EffectOp), lambda _: ""))

LHS_RULES.append(AdHocRule(lambda _: True, _assignment))
