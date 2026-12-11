# Copyright (c) AIoWay Authors - All Rights Reserved

"`SeqRuleList`: rules tried in order, the first that `handles` an item `process`es it. O(n)."

import collections
import typing
from collections import abc as cabc

from . import RuleList, _as_tuple, _name, _render

__all__ = [
    "Rule",
    "AdHocRule",
    "EqRule",
    "IsRule",
    "TypeRule",
    "KeyRule",
    "SeqRuleList",
    "RegRuleList",
    "rule_list",
    "reg_rule_list",
]


class Rule[I = typing.Any, O = typing.Any](typing.Protocol):
    """
    Computes `O` from the `I` items it `handles`.

    A `SeqRuleList` of rules is equivalent to::

        def rules(item):
            if rule_1.handles(item):
                return rule_1.process(item)
            if rule_2.handles(item):
                return rule_2.process(item)
            ...
            return None

    So any context a rule needs can be saved as part of `item`.
    """

    # Properties (read only) so that `NamedTuple` fields and methods both match.
    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        "Whether this rule applies to an item."
        ...

    @property
    def process(self) -> cabc.Callable[[I], O]:
        "Compute the result for an item this rule `handles`."
        ...


class AdHocRule[I = typing.Any, O = typing.Any](typing.NamedTuple):
    "A `Rule` from 2 functions."

    handles: cabc.Callable[[I], bool]
    process: cabc.Callable[[I], O]


class EqRule[I = typing.Any, O = typing.Any](typing.NamedTuple):
    "Handles items `== target`."

    target: I
    process: cabc.Callable[[I], O]

    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        return lambda item: item == self.target


class IsRule[I = typing.Any, O = typing.Any](typing.NamedTuple):
    "Handles items `is target`."

    target: I
    process: cabc.Callable[[I], O]

    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        return lambda item: item is self.target


class TypeRule[I = typing.Any, O = typing.Any](typing.NamedTuple):
    "Handles items that are `isinstance(item, types)`."

    types: type | tuple[type, ...]
    process: cabc.Callable[[I], O]

    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        return lambda item: isinstance(item, self.types)


class KeyRule[I = typing.Any, O = typing.Any, K = typing.Any](typing.NamedTuple):
    "Handles items with `key(item) == target`."

    key: cabc.Callable[[I], K]
    target: K
    process: cabc.Callable[[I], O]

    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        return lambda item: self.key(item) == self.target


class SeqRuleList[I = typing.Any, O = typing.Any](
    cabc.Sequence[Rule[I, O]], RuleList[I, O, cabc.Callable[[I], bool]]
):
    "Rules tried one by one, the first that `handles` an item `process`es it."

    def __init__(self, rules: cabc.Iterable[Rule[I, O]] = (), /) -> None:
        self._rules = list(rules)

    def __call__(self, item: I, /) -> O | None:
        for rule in self._rules:
            if rule.handles(item):
                return rule.process(item)

        return None

    def __len__(self) -> int:
        return len(self._rules)

    @typing.overload
    def __getitem__(self, index: int) -> Rule[I, O]: ...

    @typing.overload
    def __getitem__(self, index: slice) -> typing.Self: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self._rules[index])

        return self._rules[index]

    def __repr__(self) -> str:
        return _render(type(self).__name__, _groups(self._rules, _rule_to_key_strings))

    def items(
        self,
    ) -> cabc.Iterator[tuple[cabc.Callable[[I], bool], cabc.Callable[[I], O]]]:
        return ((rule.handles, rule.process) for rule in self._rules)


class RegRuleList[I = typing.Any, O = typing.Any](SeqRuleList[I, O]):
    "A `SeqRuleList` that can `append`, with a decorator to register each kind."

    def append(self, rule: Rule[I, O], /) -> None:
        self._rules.append(rule)

    def register_adhoc(self, handles: cabc.Callable[[I], bool]):
        "Decorator to register an ad-hoc rule."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(AdHocRule(handles, process))
            return process

        return decorator

    def register_eq(self, target: I, /):
        "Decorator to register a rule for items `== target`."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(EqRule(target, process))
            return process

        return decorator

    def register_type(self, types: type | tuple[type, ...], /):
        "Decorator to register a rule for items `isinstance(item, types)`."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(TypeRule(types, process))
            return process

        return decorator

    def register_key[K](self, key: cabc.Callable[[I], K], target: K, /):
        "Decorator to register a rule for items `key(item) == target`."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(KeyRule(key, target, process))
            return process

        return decorator


def _groups[R: Rule, C](
    rules: cabc.Iterable[R], handles_strings: cabc.Callable[[R], cabc.Iterable[C]]
) -> cabc.Iterator[tuple[set[C], cabc.Callable]]:
    "Groups `handles` of `rules` by `process`."

    grouped: dict[cabc.Callable, set[C]] = collections.defaultdict(set)
    for rule in rules:
        grouped[rule.process].update(handles_strings(rule))

    for impl, group in grouped.items():
        yield group, impl


def _rule_to_key_strings(rule: Rule) -> set[str]:
    """
    Display the `handles` conditions as strings.
    Since a rule is many handles -> 1 process,
    this returns the "many handles"'s representation.
    """

    match rule:
        case TypeRule(types=types):
            return {_name(t) for t in _as_tuple(types)}
        case EqRule(target=target):
            return {f"== {target!r}"}
        case IsRule(target=target):
            return {f"is {target!r}"}
        case KeyRule(key=key, target=target):
            return {f"{_name(key)} == {target!r}"}
        case _:
            return {_name(rule.handles)}


def rule_list[I, O](*rules: Rule[I, O]) -> SeqRuleList[I, O]:
    return SeqRuleList(rules)


def reg_rule_list[I, O](*rules: Rule[I, O]) -> RegRuleList[I, O]:
    return RegRuleList(rules)
