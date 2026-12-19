# Copyright (c) AIoWay Authors - All Rights Reserved

"Loose collections: a plain tuple / dict, NOT homogeneous (no shared batch). Not null if all items are."

import abc
import typing
from collections import abc as cabc

from .tspecs import TSpec, InvalidValueForTSpec, NotNullTSpec, ShapeMixin
from .extends import ComposedSearchExtends

__all__ = [
    "CollectionTSpec",
    "TupleTSpec",
    "DictTSpec",
    "check_exact_items",
    "check_optional_items",
]


class CollectionTSpec[T = typing.Any](
    ComposedSearchExtends, ShapeMixin, TSpec[T], abc.ABC
):
    "Base of loose collections: str keys, each item in its own `TSpec`, compared per key."

    def _extends_bases(self) -> cabc.Sequence[TSpec]:
        not_null = all(
            d.is_sub(NotNullTSpec()) for d in self.__tspec_fields__.values()
        )
        return [NotNullTSpec()] if not_null else []

    @property
    @abc.abstractmethod
    def __tspec_fields__(self) -> cabc.Mapping[str, TSpec]:
        raise NotImplementedError

    @abc.abstractmethod
    def _items(self, obj: T, /) -> cabc.Mapping[str, typing.Any]:
        "`obj` as a mapping keyed like `__tspec_fields__`."

        raise NotImplementedError

    def check_type(self, obj: T, /) -> None:
        check_exact_items(self._items(obj), self.__tspec_fields__)

    def check_data(self, obj: T, /) -> None:
        items = self._items(obj)

        for key, tspec in self.__tspec_fields__.items():
            tspec.check_data(items[key])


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

    def check_type(self, obj: cabc.Mapping, /) -> None:
        check_optional_items(self._items(obj), self.fields, self.optional)

    def check_data(self, obj: cabc.Mapping, /) -> None:
        items = self._items(obj)

        for key, tspec in self._present(items):
            tspec.check_data(items[key])

    def _present(self, items: cabc.Mapping) -> list[tuple[str, TSpec]]:
        "Required keys, and the optional keys present in `items`."

        opt = [(k, d) for k, d in self.optional.items() if k in items]
        return [*self.fields.items(), *opt]

    def _items(self, obj: cabc.Mapping, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, cabc.Mapping):
            raise InvalidValueForTSpec(f"Expected a mapping, got {type(obj)=}.")

        return obj


# Check utils ====


def check_exact_items(
    items: cabc.Mapping[str, typing.Any], fields: cabc.Mapping[str, TSpec]
) -> None:
    "`items` has exactly the keys of `fields`, each item `check_type`d by its tspec."

    if items.keys() != fields.keys():
        raise InvalidValueForTSpec(f"keys {list(items)}, expected {list(fields)}")

    for key, tspec in fields.items():
        tspec.check_type(items[key])


def check_optional_items(
    items: cabc.Mapping[str, typing.Any],
    fields: cabc.Mapping[str, TSpec],
    optional: cabc.Mapping[str, TSpec],
) -> None:
    "`items` has all keys of `fields`, `optional` keys checked if present, other keys allowed."

    if missing := fields.keys() - items.keys():
        raise InvalidValueForTSpec(f"missing keys {sorted(missing)}")

    for key, tspec in [*fields.items(), *optional.items()]:
        if key in items:
            tspec.check_type(items[key])
