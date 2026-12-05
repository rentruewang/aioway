# Copyright (c) AIoWay Authors - All Rights Reserved

"The LHS of a statement, e.g. `var = ` or `return `."

import typing

from aioway._utils import AdHocRule, RuleList

from ..ops import Op
lazy from .codes import VarName

__all__ = ["LHS_RULES", "LhsItem"]


class LhsItem(typing.NamedTuple):
    "The op to render the LHS for, with its context."

    op: Op
    "The op of the statement."

    vars: VarName
    "The (local) variable manager."

    output: Op
    "The function's output."


LHS_RULES: RuleList[LhsItem, str] = RuleList(
    [
        AdHocRule(lambda it: it.op is it.output, lambda _: "return "),
        AdHocRule(lambda _: True, lambda it: it.vars.get_or_name(it.op) + " = "),
    ]
)
"The LHS rules, tried in order."
