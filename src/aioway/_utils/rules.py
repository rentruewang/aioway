# Copyright (c) AIoWay Authors - All Rights Reserved

"""
Rule lists: `(cond, handler)` pairs, the first matching `cond` handles an item.

2 backends, built only by the factory functions:

- `seq_rule_list`: `cond` is a predicate, tried in order. O(n).
- `eq_rule_list`, `is_rule_list`, `type_rule_list`: `cond` is a key, looked up. O(1) per key.
"""

import abc
import collections
import types
import typing
from collections import abc as cabc

__all__ = [
    "RuleItem",
    "RuleList",
    "SeqRuleList",
    "DictRuleList",
    "seq_rule_list",
    "eq_rule_list",
    "is_rule_list",
    "type_rule_list",
]

type Cond[I] = cabc.Callable[[I], bool]
type Handler[I, O] = cabc.Callable[[I], O]


class RuleItem[I = typing.Any, O = typing.Any, K = typing.Any](typing.Protocol):
    "A `(cond, handler)` pair of a `RuleList`."

    @property
    def cond(self) -> K: ...

    @property
    def handler(self) -> cabc.Callable[[I], O]: ...


class RuleList[I = typing.Any, O = typing.Any, K = typing.Any](typing.Protocol):
    "`(cond, handler)` pairs, the first matching `cond` handles an item."

    def __call__(self, item: I, /) -> O | None:
        "`None` if no rule handles `item`."
        ...

    def __len__(self) -> int: ...

    def __repr__(self) -> str: ...

    def items(self) -> cabc.Iterable[RuleItem[I, O, K]]: ...


class _Item[I, O, K](typing.NamedTuple):
    cond: K
    handler: cabc.Callable[[I], O]


# Seq backend ====


class _SeqRuleList[I = typing.Any, O = typing.Any]:
    "Predicates tried in order, the first that holds handles the item."

    def __init__(self, pairs: cabc.Iterable[tuple[Cond[I], Handler[I, O]]]) -> None:
        self._items = [_Item(cond, handler) for cond, handler in pairs]

    def __call__(self, item: I, /) -> O | None:
        for cond, handler in self._items:
            if cond(item):
                return handler(item)

        return None

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return _render("SeqRuleList", self._items, _name)

    def items(self) -> list[_Item[I, O, cabc.Callable[[I], bool]]]:
        return list(self._items)

    def append(self, cond: Cond[I], handler: Handler[I, O], /) -> None:
        self._items.append(_Item(cond, handler))

    def register(self, cond: cabc.Callable[[I], bool], /):
        "Decorator to append a rule for items where `cond(item)`."

        def decorator(handler: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            self.append(cond, handler)
            return handler

        return decorator

    def copy(self) -> typing.Self:
        return type(self)(self._items)


type SeqRuleList[I = typing.Any, O = typing.Any] = _SeqRuleList[I, O]


def seq_rule_list[I, O](
    *pairs: tuple[cabc.Callable[[I], bool], cabc.Callable[[I], O]],
) -> SeqRuleList[I, O]:
    return _SeqRuleList(pairs)


# Dict backend ====


class _DictRuleList[I = typing.Any, O = typing.Any, K = typing.Any](
    cabc.MutableMapping[K, cabc.Callable[[I], O]]
):
    "Keys looked up, re-registering a key overwrites it."

    def __init__(self, pairs: cabc.Iterable[tuple[K, cabc.Callable[[I], O]]]) -> None:
        self._map: dict[typing.Any, typing.Any] = {}
        for key, handler in pairs:
            self[key] = handler

    @abc.abstractmethod
    def _keys_of(self, item: I, /) -> cabc.Iterable[K]:
        "Candidate keys of `item`, in priority order."

    @abc.abstractmethod
    def _key_str(self, key: K, /) -> str: ...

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
        return _render(type(self).__name__.lstrip("_"), self.items(), self._key_str)

    def items(self) -> list[_Item[I, O, K]]:  # pyrefly: ignore[bad-override]
        return [_Item(key, self[key]) for key in self]

    def register(self, *keys: K):
        "Decorator to set the handler of each of `keys`."

        def decorator(handler: cabc.Callable[[I], O], /) -> cabc.Callable[[I], O]:
            for key in keys:
                self[key] = handler
            return handler

        return decorator


class _EqRuleList[I = typing.Any, O = typing.Any](_DictRuleList[I, O, I]):
    "Looks up `item` by `==`. Unhashable items match nothing."

    def _keys_of(self, item: I, /) -> cabc.Iterable[I]:
        try:
            hash(item)
        except TypeError:
            return ()
        return (item,)

    def _key_str(self, key: I, /) -> str:
        return f"== {key!r}"


class _IsRuleList[I = typing.Any, O = typing.Any](_DictRuleList[I, O, I]):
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


class _TypeRuleList[I = typing.Any, O = typing.Any](_DictRuleList[I, O, type]):
    "Looks up `type(item)`, then its bases by MRO. `self[cls]` is exact."

    def _keys_of(self, item: I, /) -> cabc.Iterable[type]:
        return type(item).__mro__

    def _key_str(self, key: type, /) -> str:
        return _name(key)

    def __setitem__(self, key: type, handler: cabc.Callable[[I], O], /) -> None:
        assert isinstance(handler, types.FunctionType), handler
        super().__setitem__(key, handler)


type DictRuleList[I = typing.Any, O = typing.Any, K = typing.Any] = _DictRuleList[
    I, O, K
]


def eq_rule_list[I, O](
    *pairs: tuple[I, cabc.Callable[[I], O]],
) -> DictRuleList[I, O, I]:
    return _EqRuleList(pairs)


def is_rule_list[I, O](
    *pairs: tuple[I, cabc.Callable[[I], O]],
) -> DictRuleList[I, O, I]:
    return _IsRuleList(pairs)


def type_rule_list[I, O](
    *pairs: tuple[type, cabc.Callable[[I], O]],
) -> DictRuleList[I, O, type]:
    return _TypeRuleList(pairs)


# Helpers ====


def _render[K](
    title: str,
    items: cabc.Iterable[_Item[typing.Any, typing.Any, K]],
    key_str: cabc.Callable[[K], str],
) -> str:
    "One line per handler: `cond1, cond2 => handler`."

    grouped: dict[cabc.Callable, set[str]] = collections.defaultdict(set)
    for cond, handler in items:
        grouped[handler].add(key_str(cond))

    lines = (
        f"    {', '.join(sorted(conds))} => {_name(handler)}\n"
        for handler, conds in grouped.items()
    )
    return f"{title}: {{\n{''.join(lines)}}}"


def _name(obj: object) -> str:
    return getattr(obj, "__qualname__", None) or repr(obj)
