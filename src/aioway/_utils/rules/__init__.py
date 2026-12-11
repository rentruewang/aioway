# Copyright (c) AIoWay Authors - All Rights Reserved

"Rule lists: the first rule that handles an item processes it."

import abc
import typing
from collections import abc as cabc

__all__ = [
    "Rule",
    "AdHocRule",
    "EqRule",
    "IsRule",
    "TypeRule",
    "KeyRule",
    "RuleList",
    "SeqRuleList",
    "RegRuleList",
    "DictRuleList",
    "TypeRuleList",
    "EqRuleList",
    "IsRuleList",
    "rule_list",
    "reg_rule_list",
    "type_rule_list",
    "eq_rule_list",
    "is_rule_list",
]


class RuleList[I = typing.Any, O = typing.Any, K = typing.Any](abc.ABC):
    "Pairs of `(cond, handler)`, the first matching `cond` handles an item."

    @abc.abstractmethod
    def __call__(self, item: I, /) -> O | None:
        "`None` if no rule handles `item`."

    @abc.abstractmethod
    def __len__(self) -> int: ...

    @abc.abstractmethod
    def __repr__(self) -> str: ...

    @abc.abstractmethod
    def items(self) -> cabc.Iterable[tuple[K, cabc.Callable[[I], O]]]:
        "Yields `(cond, handler)`."


def _as_tuple(types: type | tuple[type, ...]) -> tuple[type, ...]:
    return types if isinstance(types, tuple) else (types,)


def _render(title: str, groups: cabc.Iterable[tuple[set[str], cabc.Callable]]) -> str:
    "One line per `impl`: `cond1, cond2 => impl`."

    lines = (
        f"    {', '.join(sorted(conds))} => {_name(impl)}\n" for conds, impl in groups
    )
    return f"{title}: {{\n{''.join(lines)}}}"


def _name(obj: object) -> str:
    return getattr(obj, "__qualname__", None) or repr(obj)


# After `RuleList` and the helpers, which `seqs` and `dicts` import.
from .dicts import *  # noqa: E402
from .seqs import *  # noqa: E402
