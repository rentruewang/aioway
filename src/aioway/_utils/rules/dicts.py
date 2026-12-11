# Copyright (c) AIoWay Authors - All Rights Reserved

"`DictRuleList`: rules keyed by a lookup, re-registering a key overwrites it. O(1) per candidate key."

import abc
import collections
import types
import typing
from collections import abc as cabc

from . import RuleList, _as_tuple, _name, _render
from .seqs import EqRule, IsRule, TypeRule

__all__ = [
    "DictRuleList",
    "TypeRuleList",
    "EqRuleList",
    "IsRuleList",
    "type_rule_list",
    "eq_rule_list",
    "is_rule_list",
]


type TypeRuleList[I = typing.Any, O = typing.Any] = _TypeRuleList[I, O]
type EqRuleList[I = typing.Any, O = typing.Any] = _EqRuleList[I, O]
type IsRuleList[I = typing.Any, O = typing.Any] = _IsRuleList[I, O]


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
        return _render(
            type(self).__name__.lstrip("_"), ((g, h) for h, g in grouped.items())
        )

    def _register(self, keys: cabc.Iterable[K], /):
        def decorator(process: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            for key in keys:
                self[key] = process
            return process

        return decorator


class _TypeRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, type]):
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


class _EqRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, I]):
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


class _IsRuleList[I = typing.Any, O = typing.Any](DictRuleList[I, O, I]):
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


def type_rule_list[I, O](*rules: TypeRule[I, O]) -> TypeRuleList[I, O]:
    return _TypeRuleList((t, r.process) for r in rules for t in _as_tuple(r.types))


def eq_rule_list[I, O](*rules: EqRule[I, O]) -> EqRuleList[I, O]:
    return _EqRuleList((r.target, r.process) for r in rules)


def is_rule_list[I, O](*rules: IsRule[I, O]) -> IsRuleList[I, O]:
    return _IsRuleList((r.target, r.process) for r in rules)
