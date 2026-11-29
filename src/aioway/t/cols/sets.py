# Copyright (c) AIoWay Authors - All Rights Reserved

"A set of tensors."

import typing
from collections import abc as cabc

import tensordict as td
import torch

__all__ = ["TSet"]


class TSet(td.TensorClass):
    """
    Conceptually, a `set[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = `str(id(val))` and `val` is the tensor.
    """

    data: td.TensorDict
    "The tensors, keyed by their id."

    @property
    def length(self) -> int:
        return len(self.data.keys())

    def has(self, tensor: torch.Tensor) -> bool:
        return _key(tensor) in self.data.keys()

    def tensors(self) -> list[torch.Tensor]:
        "The tensors, in insertion order."

        return list(self.data.values())

    def insert(self, tensor: torch.Tensor) -> None:
        self.data[_key(tensor)] = tensor

    def remove(self, tensor: torch.Tensor) -> None:
        if self.has(tensor):
            del self.data[_key(tensor)]

    @classmethod
    def from_tensors(cls, tensors: cabc.Iterable[torch.Tensor] = (), /) -> typing.Self:
        "Deduplicates `tensors` by identity, keeping the first occurrence."

        tset = cls(data=td.TensorDict({}, batch_size=[]), batch_size=[])

        for tensor in tensors:
            tset.add(tensor)

        return tset


def _key(tensor: torch.Tensor) -> str:
    return str(id(tensor))
