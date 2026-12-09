# Copyright (c) AIoWay Authors - All Rights Reserved

"Loose collections: a plain tuple / dict of pure values, NOT homogeneous (no shared batch). Plus `EffectTupleDomain`, the effect tuple."

import abc
import typing
from collections import abc as cabc

from .domains import Domain, EffectDomain, InvalidValueForDomain, PureDomain

__all__ = ["CollectionDomain", "TupleDomain", "DictDomain", "EffectTupleDomain"]


class CollectionDomain[T = typing.Any](PureDomain[T], abc.ABC):
    "Base of loose collections: str keys, each item in its own `PureDomain`, compared per key."

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return [PureDomain()]

    @property
    @abc.abstractmethod
    def __domain_fields__(self) -> cabc.Mapping[str, PureDomain]:
        raise NotImplementedError

    @abc.abstractmethod
    def _items(self, obj: T, /) -> cabc.Mapping[str, typing.Any]:
        "`obj` as a mapping keyed like `__domain_fields__`."

        raise NotImplementedError

    def check_type(self, obj: T, /) -> None:
        super().check_type(obj)
        items = self._items(obj)
        fields = self.__domain_fields__

        if items.keys() != fields.keys():
            raise InvalidValueForDomain(f"keys {list(items)}, expected {list(fields)}")

        for key, domain in fields.items():
            domain.check_type(items[key])

    def check_data(self, obj: T, /) -> None:
        items = self._items(obj)

        for key, domain in self.__domain_fields__.items():
            domain.check_data(items[key])


class TupleDomain(CollectionDomain[tuple]):
    "A plain tuple, keys `'0'`, `'1'`, ... E.g. `torch.max` -> `(values, indices)`."

    domains: tuple[PureDomain, ...]
    "The domain of each item."

    def __post_init__(self) -> None:
        if not all(isinstance(d, PureDomain) for d in self.domains):
            raise ValueError(f"Items must be `PureDomain`s. Got {self.domains=}.")

    def __str__(self) -> str:
        return "(" + ", ".join(str(d) for d in self.domains) + ")"

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, PureDomain]:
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

    fields: frozendict[str, PureDomain]
    "The domain of each required key."

    optional: frozendict[str, PureDomain] = frozendict()
    "The domain of each optional key, checked if present."

    def __post_init__(self) -> None:
        domains = [*self.fields.values(), *self.optional.values()]
        if not all(isinstance(d, PureDomain) for d in domains):
            raise ValueError(f"Values must be `PureDomain`s. Got {self.fields=}.")

        if both := self.fields.keys() & self.optional.keys():
            raise ValueError(f"Keys both required and optional: {sorted(both)}.")

    def __str__(self) -> str:
        return "{" + ", ".join(f"{k}: {v}" for k, v in self.fields.items()) + "}"

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, PureDomain]:
        return self.fields

    def check_type(self, obj: cabc.Mapping, /) -> None:
        PureDomain.check_type(self, obj)
        items = self._items(obj)

        # Missing required.
        if missing := self.fields.keys() - items.keys():
            raise InvalidValueForDomain(f"missing keys {sorted(missing)}")

        for key, domain in self._present(items):
            domain.check_type(items[key])

    def check_data(self, obj: cabc.Mapping, /) -> None:
        items = self._items(obj)

        for key, domain in self._present(items):
            domain.check_data(items[key])

    def _present(self, items: cabc.Mapping) -> list[tuple[str, PureDomain]]:
        "Required keys, and the optional keys present in `items`."

        opt = [(k, d) for k, d in self.optional.items() if k in items]
        return [*self.fields.items(), *opt]

    def _items(self, obj: cabc.Mapping, /) -> cabc.Mapping[str, typing.Any]:
        if not isinstance(obj, cabc.Mapping):
            raise InvalidValueForDomain(f"Expected a mapping, got {type(obj)=}.")

        return obj


class EffectTupleDomain(EffectDomain[tuple]):
    "An effect tuple, items in any domain (may be `UnitDomain`), keys `'0'`, `'1'`, ... E.g. `GatherOp`."

    domains: tuple[Domain, ...]
    "The domain of each item."

    def __str__(self) -> str:
        return "EffectTuple(" + ", ".join(str(d) for d in self.domains) + ")"

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, Domain]:
        return {str(i): d for i, d in enumerate(self.domains)}

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return [EffectDomain()]

    def check_type(self, obj: tuple, /) -> None:
        if not isinstance(obj, tuple) or len(obj) != len(self.domains):
            raise InvalidValueForDomain(
                f"Expected a tuple of {len(self.domains)}, got {type(obj)=}."
            )

        for domain, item in zip(self.domains, obj):
            domain.check_type(item)

    def check_data(self, obj: tuple, /) -> None:
        for domain, item in zip(self.domains, obj):
            domain.check_data(item)
