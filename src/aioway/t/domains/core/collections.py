# Copyright (c) AIoWay Authors - All Rights Reserved

"Loose collections: a plain tuple / dict, NOT homogeneous (no shared batch). Not null if all items are."

import abc
import typing
from collections import abc as cabc

from .domains import Domain, InvalidValueForDomain, NotNullDomain, ShapeMixin
from .extends import ComposedSearchExtends

__all__ = [
    "CollectionDomain",
    "TupleDomain",
    "DictDomain",
    "check_exact_items",
    "check_optional_items",
]


class CollectionDomain[T = typing.Any](
    ComposedSearchExtends, ShapeMixin, Domain[T], abc.ABC
):
    "Base of loose collections: str keys, each item in its own `Domain`, compared per key."

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        not_null = all(
            d.is_sub(NotNullDomain()) for d in self.__domain_fields__.values()
        )
        return [NotNullDomain()] if not_null else []

    @property
    @abc.abstractmethod
    def __domain_fields__(self) -> cabc.Mapping[str, Domain]:
        raise NotImplementedError

    @abc.abstractmethod
    def _items(self, obj: T, /) -> cabc.Mapping[str, typing.Any]:
        "`obj` as a mapping keyed like `__domain_fields__`."

        raise NotImplementedError

    def check_type(self, obj: T, /) -> None:
        check_exact_items(self._items(obj), self.__domain_fields__)

    def check_data(self, obj: T, /) -> None:
        items = self._items(obj)

        for key, domain in self.__domain_fields__.items():
            domain.check_data(items[key])


class TupleDomain(CollectionDomain[tuple]):
    "A plain tuple, keys `'0'`, `'1'`, ... E.g. `torch.max` -> `(values, indices)`."

    domains: tuple[Domain, ...]
    "The domain of each item."

    def __str__(self) -> str:
        return "(" + ", ".join(str(d) for d in self.domains) + ")"

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, Domain]:
        return {str(i): d for i, d in enumerate(self.domains)}

    def _items(self, obj: tuple, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, tuple):
            raise InvalidValueForDomain(f"Expected a tuple, got {type(obj)=}.")

        return {str(i): item for i, item in enumerate(obj)}


class DictDomain(CollectionDomain[cabc.Mapping]):
    """
    A mapping (e.g. `dict`, HF `BatchEncoding`) with these str keys. Loose, unlike the homogeneous `TDictDomain`.
    `optional` keys are checked if present, other keys are allowed.
    """

    fields: frozendict[str, Domain]
    "The domain of each required key."

    optional: frozendict[str, Domain] = frozendict()
    "The domain of each optional key, checked if present."

    def __post_init__(self) -> None:
        if both := self.fields.keys() & self.optional.keys():
            raise ValueError(f"Keys both required and optional: {sorted(both)}.")

    def __str__(self) -> str:
        return "{" + ", ".join(f"{k}: {v}" for k, v in self.fields.items()) + "}"

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, Domain]:
        return self.fields

    def check_type(self, obj: cabc.Mapping, /) -> None:
        check_optional_items(self._items(obj), self.fields, self.optional)

    def check_data(self, obj: cabc.Mapping, /) -> None:
        items = self._items(obj)

        for key, domain in self._present(items):
            domain.check_data(items[key])

    def _present(self, items: cabc.Mapping) -> list[tuple[str, Domain]]:
        "Required keys, and the optional keys present in `items`."

        opt = [(k, d) for k, d in self.optional.items() if k in items]
        return [*self.fields.items(), *opt]

    def _items(self, obj: cabc.Mapping, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, cabc.Mapping):
            raise InvalidValueForDomain(f"Expected a mapping, got {type(obj)=}.")

        return obj


# Check utils ====


def check_exact_items(
    items: cabc.Mapping[str, typing.Any], fields: cabc.Mapping[str, Domain]
) -> None:
    "`items` has exactly the keys of `fields`, each item `check_type`d by its domain."

    if items.keys() != fields.keys():
        raise InvalidValueForDomain(f"keys {list(items)}, expected {list(fields)}")

    for key, domain in fields.items():
        domain.check_type(items[key])


def check_optional_items(
    items: cabc.Mapping[str, typing.Any],
    fields: cabc.Mapping[str, Domain],
    optional: cabc.Mapping[str, Domain],
) -> None:
    "`items` has all keys of `fields`, `optional` keys checked if present, other keys allowed."

    if missing := fields.keys() - items.keys():
        raise InvalidValueForDomain(f"missing keys {sorted(missing)}")

    for key, domain in [*fields.items(), *optional.items()]:
        if key in items:
            domain.check_type(items[key])
