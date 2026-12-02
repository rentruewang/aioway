# Copyright (c) AIoWay Authors - All Rights Reserved

"A module for composite `Dset`s."

import abc
import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t import NotNullDomain, TDictDomain

from .dsets import Dset, IdxDset

__all__ = [
    "CompositeDset",
    "ComposedDset",
    "IdxComposedDset",
    "InputTarget",
    "InputTargetLikeDset",
    "InputTargetDset",
]


class CompositeDset(Dset, abc.ABC):
    """
    A `Dset` that the data should be composites.
    """

    if typing.TYPE_CHECKING:

        @property
        @typing.override
        @abc.abstractmethod
        def __domain__(self) -> TDictDomain:
            raise NotImplementedError


class ComposedDset(CompositeDset):
    def __init__(self, **dsets: Dset) -> None:
        self._dsets = dsets

    @property
    @typing.override
    def __domain__(self) -> TDictDomain:
        "The composed domain, one entry per `Dset`."

        return TDictDomain.from_mapping(
            {key: val.__domain__ for key, val in self.dsets.items()}
        )

    @property
    def dsets(self) -> cabc.Mapping[str, Dset]:
        return self._dsets


class IdxComposedDset(ComposedDset, IdxDset):
    if typing.TYPE_CHECKING:

        @property
        def dsets(self) -> cabc.Mapping[str, IdxDset]: ...

    def __init__(self, **dsets: IdxDset) -> None:

        super().__init__(**dsets)

        if (lengths := len({len(dset) for dset in dsets.values()})) != 1:
            raise ValueError(
                f"The lengths of the given datasets do not match. Found {lengths=}."
            )

    def __len__(self) -> int:
        return len(next(iter(self.dsets.values())))

    def __getitem__(self, idx):
        return td.TensorDict({k: d[idx] for k, d in self.dsets.items()})

    def __getitems__(self, idx):
        return td.TensorDict({k: d.__getitems__(idx) for k, d in self.dsets.items()})


class InputTarget(td.TensorClass):
    input: td.TensorDictBase | torch.Tensor
    "The input field."

    target: td.TensorDictBase | torch.Tensor
    "The target field."


class InputTargetLikeDset(IdxDset, abc.ABC):
    @property
    def __domain__(self) -> TDictDomain:
        return TDictDomain.from_mapping(
            {"input": self.input_domain, "target": self.target_domain}
        )

    @property
    @abc.abstractmethod
    def input_domain(self) -> NotNullDomain:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def target_domain(self) -> NotNullDomain:
        raise NotImplementedError


class InputTargetDset(InputTargetLikeDset):
    def __init__(self, input: IdxDset, target: IdxDset):
        self._input = input
        self._target = target

    def __len__(self) -> int:
        return len(self.input)

    def __getitem__(self, idx):
        return InputTarget(input=self.input[idx], target=self.target[idx])

    def __getitems__(self, idx):
        return InputTarget(
            input=self.input.__getitems__(idx), target=self.target.__getitems__(idx)
        )

    @property
    def input(self) -> IdxDset:
        return self._input

    @property
    def target(self) -> IdxDset:
        return self._target

    @property
    def input_domain(self) -> NotNullDomain:
        return self.input.__domain__

    @property
    def target_domain(self) -> NotNullDomain:
        return self.target.__domain__
