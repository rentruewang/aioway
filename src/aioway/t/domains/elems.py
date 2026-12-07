# Copyright (c) AIoWay Authors - All Rights Reserved

"Domains of elements: values that cannot be composed, e.g. `Pair` and `TensorDict`."

import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t._utils import tcol_to_tdict
from aioway.t.attrs import ShapeGlob, SizedMixin

from .domains import InvalidValueForDomain, PureDomain

__all__ = [
    "Pair",
    "PairDomain",
    "TDictDomain",
]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    """
    What the model sees.
    """

    target: torch.Tensor
    """
    What the model should predict from `input`.
    """


class PairDomain(SizedMixin, PureDomain[Pair]):
    "A `Pair` whose `input` and `target` are in these domains."

    input: PureDomain = PureDomain()
    "The domain of `input`."

    target: PureDomain = PureDomain()
    "The domain of `target`."

    @property
    def __extends__(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    @property
    def shape_glob(self) -> ShapeGlob:
        "Every dim is batch."
        return ShapeGlob()

    def check_type(self, obj: Pair, /) -> None:
        super().check_type(obj)
        if not isinstance(obj, Pair):
            raise InvalidValueForDomain(f"expected a Pair, got {type(obj).__name__}")

        self.input.check_type(obj.input)
        self.target.check_type(obj.target)

    def check_data(self, obj: Pair, /) -> None:
        super().check_data(obj)
        self.input.check_data(obj.input)
        self.target.check_data(obj.target)


class TDictDomain(SizedMixin, PureDomain[td.TensorDictBase]):
    "A `TensorDict` whose entries are in these domains. Other keys are allowed."

    domains: frozendict[str, PureDomain] = frozendict()
    "The domain of each key."

    @classmethod
    def from_mapping(cls, domains: cabc.Mapping[str, PureDomain], /) -> typing.Self:
        "Build from any mapping of key -> domain."
        return cls(frozendict(domains))

    @property
    def __extends__(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    @property
    def shape_glob(self) -> ShapeGlob:
        "Every dim is batch."
        return ShapeGlob()

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, typing.Any]:
        "Each key's domain: same keys, each entry a sub domain."
        return self.domains

    def check_type(self, obj: td.TensorDictBase, /) -> None:
        super().check_type(obj)
        obj = _tcol_to_tdict(obj)

        for key, domain in self.domains.items():
            if key not in obj.keys():
                raise InvalidValueForDomain(f"missing key {key!r}")

            domain.check_type(obj[key])

    def check_data(self, obj: td.TensorDictBase, /) -> None:
        super().check_data(obj)
        obj = _tcol_to_tdict(obj)

        for key, domain in self.domains.items():
            domain.check_data(obj[key])


def _tcol_to_tdict(obj):
    try:
        return tcol_to_tdict(obj)
    except ValueError:
        raise InvalidValueForDomain("Not a tensor collection.")
