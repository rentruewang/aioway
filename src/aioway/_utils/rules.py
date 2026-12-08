# Copyright (c) AIoWay Authors - All Rights Reserved

"Rules: the first rule that `handles` an item `process`es it."

import types
import typing
from collections import abc as cabc

__all__ = [
    "Rule",
    "AdHocRule",
    "EqRule",
    "TypeRule",
    "KeyRule",
    "RuleList",
    "RegRuleList",
    "TypeRuleList",
    "rule_list",
    "reg_rule_list",
    "type_rule_list",
]


# The rules themselves ====


class Rule[I = typing.Any, O = typing.Any](typing.Protocol):
    """
    Computes `O` from the `I` items it `handles`.

    A `RegisterableRuleList` of rules is equivalent to::

        def rules(item):
            if rule_1.handles(item):
                return rule_1.process(item)
            if rule_2.handles(item):
                return rule_2.process(item)
            ...
            return NotImplemented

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


# The lists of rules ====


class RuleList[I = typing.Any, O = typing.Any, R: Rule = Rule](cabc.MutableSequence[R]):
    "Rules tried in order, the first that `handles` an item `process`es it."

    def __init__(self, rules: cabc.Iterable[R] = (), /) -> None:
        self._rules = list(rules)

    def __call__(self, item: I, /) -> O | types.NotImplementedType:
        "`NotImplemented` if no rule handles `item`."

        for rule in self._rules:
            if rule.handles(item):
                return rule.process(item)

        return NotImplemented

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._rules!r})"

    def __len__(self) -> int:
        return len(self._rules)

    @typing.overload
    def __getitem__(self, index: int) -> R: ...

    @typing.overload
    def __getitem__(self, index: slice) -> typing.Self: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self._rules[index])

        return self._rules[index]

    @typing.overload
    def __setitem__(self, index: int, value: R) -> None: ...

    @typing.overload
    def __setitem__(self, index: slice, value: cabc.Iterable[R]) -> None: ...

    def __setitem__(self, index, value):
        self._rules[index] = value

    def __delitem__(self, index: int | slice) -> None:
        del self._rules[index]

    def insert(self, index: int, value: R) -> None:
        self._rules.insert(index, value)


class RegRuleList[I = typing.Any, O = typing.Any](RuleList[I, O, Rule[I, O]]):
    "A `RuleList` of any rules, with a decorator to register each kind."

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


class TypeRuleList[I = typing.Any, O = typing.Any](RuleList[I, O, TypeRule[I, O]]):
    "A mux on type: only `TypeRule`s (type checked), and can be inspected."

    def register_type(self, types: type | tuple[type, ...], /):
        "Decorator to register a rule for items `isinstance(item, types)`."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(TypeRule(types, process))
            return process

        return decorator

    def rules_of(self, cls: type, /) -> list[TypeRule[I, O]]:
        "All rules handling instances of `cls`, in order. The first one is used."

        return [r for r in self._rules if issubclass(cls, r.types)]

    def groups(self) -> dict[cabc.Callable[[I], O], tuple[type, ...]]:
        "Maps each `process` to all the types it is registered for."

        result: dict[cabc.Callable[[I], O], tuple[type, ...]] = {}
        for r in self._rules:
            types = r.types if isinstance(r.types, tuple) else (r.types,)
            result[r.process] = result.get(r.process, ()) + types
        return result


# Factories, so the implementation behind each list can change ====


def rule_list[I, O](*rules: Rule[I, O]) -> RuleList[I, O, Rule[I, O]]:
    return RuleList(rules)


def reg_rule_list[I, O](*rules: Rule[I, O]) -> RegRuleList[I, O]:
    return RegRuleList(rules)


def type_rule_list[I, O](*rules: TypeRule[I, O]) -> TypeRuleList[I, O]:
    return TypeRuleList(rules)
