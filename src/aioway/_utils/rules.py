# Copyright (c) AIoWay Authors - All Rights Reserved

"Rules: the first rule that `handles` an item `process`es it."

import abc
import collections
import types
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


# The rules themselves ====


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


# The lists of rules ====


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


class DictRuleList[I = typing.Any, O = typing.Any, K = typing.Any](
    cabc.MutableMapping[K, cabc.Callable[[I], O]], RuleList[I, O, K]
):
    "Rules keyed by `K`: dispatch is a lookup, never a scan."

    def __init__(
        self, pairs: cabc.Iterable[tuple[K, cabc.Callable[[I], O]]] = (), /
    ) -> None:
        self._map: dict[typing.Any, typing.Any] = {}
        for key, handler in pairs:
            self[key] = handler

    @abc.abstractmethod
    def _keys_of(self, item: I, /) -> cabc.Iterable[K]:
        "Candidate keys for `item`, in priority order."

    def _key_str(self, key: K, /) -> str:
        return repr(key)

    def __call__(self, item: I, /) -> O | None:
        for key in self._keys_of(item):
            try:
                handler = self[key]
            except KeyError:
                continue
            return handler(item)

        return None

    def __getitem__(self, key: K, /) -> cabc.Callable[[I], O]:
        return self._map[key]

    def __setitem__(self, key: K, handler: cabc.Callable[[I], O], /) -> None:
        self._map[key] = handler

    def __delitem__(self, key: K, /) -> None:
        del self._map[key]

    def __iter__(self) -> cabc.Iterator[K]:
        return iter(self._map)

    def __len__(self) -> int:
        return len(self._map)

    def __repr__(self) -> str:
        grouped: dict[cabc.Callable, set[str]] = collections.defaultdict(set)
        for key, handler in self.items():
            grouped[handler].add(self._key_str(key))
        return _render(type(self).__name__, ((g, h) for h, g in grouped.items()))

    def _register(self, keys: cabc.Iterable[K], /):
        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            for key in keys:
                self[key] = process
            return process

        return decorator


class TypeRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, type]):
    "Looks up `type(item)`, then its bases by MRO. `self[cls]` is exact."

    def _keys_of(self, item: I, /) -> cabc.Iterable[type]:
        return type(item).__mro__

    def _key_str(self, key: type, /) -> str:
        return _name(key)

    def __setitem__(self, key: type, handler: cabc.Callable[[I], O], /) -> None:
        assert isinstance(handler, types.FunctionType), handler
        super().__setitem__(key, handler)

    def register_type(self, types: type | tuple[type, ...], /):
        "Decorator to register a handler for each of `types`."

        return self._register(_as_tuple(types))


class EqRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, I]):
    "Looks up `item` by `==` (hash). Unhashable items match nothing."

    def _keys_of(self, item: I, /) -> cabc.Iterable[I]:
        try:
            hash(item)
        except TypeError:
            return ()
        return (item,)

    def _key_str(self, key: I, /) -> str:
        return f"== {key!r}"

    def register_eq(self, target: I, /):
        "Decorator to register a handler for items `== target`."

        return self._register((target,))


class IsRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, I]):
    "Looks up `item` by identity. Keys may be unhashable."

    # `id(key) -> (key, handler)`, holding `key` keeps its `id` valid.
    _map: dict[int, tuple[I, cabc.Callable[[I], O]]]

    def _keys_of(self, item: I, /) -> cabc.Iterable[I]:
        return (item,)

    def _key_str(self, key: I, /) -> str:
        return f"is {key!r}"

    def __getitem__(self, key: I, /) -> cabc.Callable[[I], O]:
        return self._map[id(key)][1]

    def __setitem__(self, key: I, handler: cabc.Callable[[I], O], /) -> None:
        self._map[id(key)] = key, handler

    def __delitem__(self, key: I, /) -> None:
        del self._map[id(key)]

    def __iter__(self) -> cabc.Iterator[I]:
        return (key for key, _ in self._map.values())

    def register_is(self, target: I, /):
        "Decorator to register a handler for items `is target`."

        return self._register((target,))


def _as_tuple(types: type | tuple[type, ...]) -> tuple[type, ...]:
    return types if isinstance(types, tuple) else (types,)


def _groups[R: Rule, C](
    rules: cabc.Iterable[R], handles_strings: cabc.Callable[[R], cabc.Iterable[C]]
) -> cabc.Iterator[tuple[set[C], cabc.Callable]]:
    "Groups `handles` of `rules` by `process`."

    grouped: dict[cabc.Callable, set[C]] = collections.defaultdict(set)
    for rule in rules:
        grouped[rule.process].update(handles_strings(rule))

    for impl, group in grouped.items():
        yield group, impl


def _render(title: str, groups: cabc.Iterable[tuple[set[str], cabc.Callable]]) -> str:
    "One line per `impl`: `cond1, cond2 => impl`."

    lines = (
        f"    {', '.join(sorted(conds))} => {_name(impl)}\n" for conds, impl in groups
    )
    return f"{title}: {{\n{''.join(lines)}}}"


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


def _name(obj: object) -> str:
    return getattr(obj, "__qualname__", None) or repr(obj)


# Factories, so the implementation behind each list can change ====


def rule_list[I, O](*rules: Rule[I, O]) -> SeqRuleList[I, O]:
    return SeqRuleList(rules)


def reg_rule_list[I, O](*rules: Rule[I, O]) -> RegRuleList[I, O]:
    return RegRuleList(rules)


def type_rule_list[I, O](*rules: TypeRule[I, O]) -> TypeRuleList[I, O]:
    return TypeRuleList((t, r.process) for r in rules for t in _as_tuple(r.types))


def eq_rule_list[I, O](*rules: EqRule[I, O]) -> EqRuleList[I, O]:
    return EqRuleList((r.target, r.process) for r in rules)


def is_rule_list[I, O](*rules: IsRule[I, O]) -> IsRuleList[I, O]:
    return IsRuleList((r.target, r.process) for r in rules)
