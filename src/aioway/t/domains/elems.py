# Copyright (c) AIoWay Authors - All Rights Reserved

"Domains of elements: values that cannot be composed, e.g. `Pair` and `TensorDict`."

import dataclasses as dcls
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t import tcol_to_tdict

from .domains import Domain, InvalidValueForDomain, NotNullDomain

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


class PairDomain(NotNullDomain[Pair]):
    "A `Pair` whose `input` and `target` are in these domains."

    input: NotNullDomain = NotNullDomain()
    "The domain of `input`."

    target: NotNullDomain = NotNullDomain()
    "The domain of `target`."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [NotNullDomain()]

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


class TDictDomain(NotNullDomain[td.TensorDictBase]):
    "A `TensorDict` whose entries are in these domains. Other keys are allowed."

    domains: dict[str, NotNullDomain] = dcls.field(default_factory=dict)
    "The domain of each key."

    def __hash__(self) -> int:
        return hash(frozenset(self.domains.items()))

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [NotNullDomain()]

    def __lt__(self, domain: Domain) -> bool:
        # Same keys, each entry a sub domain.
        if isinstance(domain, TDictDomain) and self != domain:
            return (
                True
                and self.domains.keys() == domain.domains.keys()
                and all(val <= domain.domains[key] for key, val in self.domains.items())
            )

        return super().__lt__(domain)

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
