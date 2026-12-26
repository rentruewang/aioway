# Copyright (c) AIoWay Authors - All Rights Reserved

"Loose collections: a plain tuple / dict, NOT homogeneous (no shared batch). Not null if all items are."

import abc
import typing
from collections import abc as cabc

from .tspecs import InvalidValueForTSpec, TSpec

__all__ = [
    "CollectionTSpec",
    "TupleTSpec",
    "DictTSpec",
    "has_exact_items",
    "has_optional_items",
    "dict_tspec",
    "tuple_tspec",
]


class CollectionTSpec[T = typing.Any](TSpec[T], abc.ABC):
    """
    Base of loose collections: str keys, each item in its own `TSpec`.

    Exists for shared parts of the collections.
    """

    @property
    @abc.abstractmethod
    def __tspec_fields__(self) -> cabc.Mapping[str, TSpec]:
        raise NotImplementedError

    @abc.abstractmethod
    def _items(self, obj: T, /) -> cabc.Mapping[str, typing.Any]:
        "`obj` as a mapping keyed like `__tspec_fields__`."

        raise NotImplementedError

    def is_in(self, obj: T, /) -> bool:
        try:
            items = self._items(obj)
        except InvalidValueForTSpec:
            return False

        return has_exact_items(items, self.__tspec_fields__)


class TupleTSpec(CollectionTSpec[tuple]):
    "A plain tuple, keys `'0'`, `'1'`, ... E.g. `torch.max` -> `(values, indices)`."

    tspecs: tuple[TSpec, ...]
    "The tspec of each item."

    def __str__(self) -> str:
        return "(" + ", ".join(str(d) for d in self.tspecs) + ")"

    @property
    def __tspec_fields__(self) -> cabc.Mapping[str, TSpec]:
        return {str(i): d for i, d in enumerate(self.tspecs)}

    def _items(self, obj: tuple, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, tuple):
            raise InvalidValueForTSpec(f"Expected a tuple, got {type(obj)=}.")

        return {str(i): item for i, item in enumerate(obj)}


class DictTSpec(CollectionTSpec[cabc.Mapping]):
    """
    A mapping (e.g. `dict`, HF `BatchEncoding`) with these str keys. Loose, unlike the homogeneous `TDictTSpec`.
    `optional` keys are checked if present, other keys are allowed.
    """

    fields: frozendict[str, TSpec]
    "The tspec of each required key."

    optional: frozendict[str, TSpec] = frozendict()
    "The tspec of each optional key, checked if present."

    def __post_init__(self) -> None:
        if both := self.fields.keys() & self.optional.keys():
            raise ValueError(f"Keys both required and optional: {sorted(both)}.")

    def __str__(self) -> str:
        return "{" + ", ".join(f"{k}: {v}" for k, v in self.fields.items()) + "}"

    @property
    def __tspec_fields__(self) -> cabc.Mapping[str, TSpec]:
        return self.fields

    def is_in(self, obj: cabc.Mapping, /) -> bool:
        try:
            items = self._items(obj)
        except InvalidValueForTSpec:
            return False

        return has_optional_items(items, self.fields, self.optional)

    def _items(self, obj: cabc.Mapping, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, cabc.Mapping):
            raise InvalidValueForTSpec(f"Expected a mapping, got {type(obj)=}.")

        return obj


# Check utils ====


def has_exact_items(
    items: cabc.Mapping[str, typing.Any], fields: cabc.Mapping[str, TSpec]
) -> bool:
    "`items` has exactly the keys of `fields`, each item in its tspec."

    return items.keys() == fields.keys() and all(
        tspec.is_in(items[key]) for key, tspec in fields.items()
    )


def has_optional_items(
    items: cabc.Mapping[str, typing.Any],
    fields: cabc.Mapping[str, TSpec],
    optional: cabc.Mapping[str, TSpec],
) -> bool:
    "`items` has all keys of `fields`, `optional` keys checked if present, other keys allowed."

    return fields.keys() <= items.keys() and all(
        tspec.is_in(items[key])
        for key, tspec in [*fields.items(), *optional.items()]
        if key in items
    )


# Constructors ====


def dict_tspec(
    fields: cabc.Mapping[str, TSpec],
    /,
    optional: cabc.Mapping[str, TSpec] = frozendict(),
) -> DictTSpec:
    "A (loose) mapping with these keys, `optional` ones checked if present. Not homogeneous, see `tdict_tspec`."

    return DictTSpec(frozendict(fields), frozendict(optional))


def tuple_tspec(*tspecs: TSpec) -> TupleTSpec:
    "A plain (loose) tuple, one tspec per item."

    return TupleTSpec(tspecs)
