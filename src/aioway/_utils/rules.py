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


class RuleList[I = typing.Any, O = typing.Any, R: Rule = Rule](cabc.Sequence[R]):
    "Rules tried one by one, the first that `handles` an item `process`es it."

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


class RegRuleList[I = typing.Any, O = typing.Any](RuleList[I, O, Rule[I, O]]):
    "A `RuleList` that can `append`, with a decorator to register each kind."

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


class TypeRuleList[I = typing.Any, O = typing.Any](
    cabc.Mapping[type, cabc.Callable[[I], O]]
):
    """
    A mux on type: a read only `Mapping` from each registered type to its `process`.

    - `keys()` are the registered types, in order.
    - `mux[cls]` is the `process` used for instances of `cls` (first match, subclasses too).
    - `groups()` shows which types share a `process`.
    """

    def __init__(self, rules: cabc.Iterable[TypeRule[I, O]] = (), /) -> None:
        self._rules = list(rules)

    def __call__(self, item: I, /) -> O | types.NotImplementedType:
        "`NotImplemented` if no rule handles `item`."

        for rule in self._rules:
            if rule.handles(item):
                return rule.process(item)

        return NotImplemented

    def register_type(self, types: type | tuple[type, ...], /):
        "Decorator to register a rule for items `isinstance(item, types)`."

        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self._rules.append(TypeRule(types, process))
            return process

        return decorator

    def __getitem__(self, cls: type, /) -> cabc.Callable[[I], O]:
        if isinstance(cls, type):
            for rule in self._rules:
                if issubclass(cls, rule.types):
                    return rule.process

        raise KeyError(cls)

    def __iter__(self) -> cabc.Iterator[type]:
        return iter(dict.fromkeys(t for r in self._rules for t in _as_tuple(r.types)))

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __repr__(self) -> str:
        pairs = ", ".join(f"{_name(k)} => {_name(self[k])}" for k in self)
        return f"{type(self).__name__}[{pairs}]"

    def groups(self) -> cabc.Iterator[tuple[tuple[type, ...], cabc.Callable[[I], O]]]:
        "Yields `(types, impl)`: all types registered with the same `impl`."

        grouped: dict[cabc.Callable[[I], O], set[type]] = {}
        for rule in self._rules:
            grouped.setdefault(rule.process, set()).update(_as_tuple(rule.types))

        for impl, group in grouped.items():
            yield tuple(group), impl


def _as_tuple(types: type | tuple[type, ...]) -> tuple[type, ...]:
    return types if isinstance(types, tuple) else (types,)


def _name(obj: object) -> str:
    return getattr(obj, "__qualname__", None) or repr(obj)


# Factories, so the implementation behind each list can change ====


def rule_list[I, O](*rules: Rule[I, O]) -> RuleList[I, O, Rule[I, O]]:
    return RuleList(rules)


def reg_rule_list[I, O](*rules: Rule[I, O]) -> RegRuleList[I, O]:
    return RegRuleList(rules)


def type_rule_list[I, O](*rules: TypeRule[I, O]) -> TypeRuleList[I, O]:
    return TypeRuleList(rules)
