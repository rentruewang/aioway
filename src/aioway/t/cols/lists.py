# Copyright (c) AIoWay Authors - All Rights Reserved

"A list of tensors."

import typing
from collections import abc as cabc

import tensordict as td
import torch

__all__ = ["TList"]


class TList(td.TensorClass):
    """
    Conceptually, a `list[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = index and `val` is the tensor.
    """

    data: td.TensorDict
    "The tensors, keyed by their index."

    @property
    def length(self) -> int:
        return len(self.data.keys())

    def at(self, i: int) -> torch.Tensor:
        "The tensor at index `i`, negative indices allowed."

        return self.data[str(range(self.length)[i])]

    def tensors(self) -> list[torch.Tensor]:
        "The tensors, in order."

        return [self.data[str(i)] for i in range(self.length)]

    def append(self, tensor: torch.Tensor) -> None:
        self.data[str(self.length)] = tensor

    def extend(self, tensors: cabc.Iterable[torch.Tensor]) -> None:
        for tensor in tensors:
            self.append(tensor)

    def insert(self, i: int, tensor: torch.Tensor) -> None:
        "Insert `tensor` before index `i`. O(n)."

        tensors = self.tensors()
        tensors.insert(i, tensor)
        self._reset(tensors)

    def remove_at(self, i: int) -> torch.Tensor:
        "Remove and return the tensor at index `i`. O(n)."

        tensors = self.tensors()
        tensor = tensors.pop(i)
        self._reset(tensors)
        return tensor

    def index(self, tensor: torch.Tensor) -> int:
        "The index of `tensor`, by identity. O(n)."

        for i, elem in enumerate(self.tensors()):
            if elem is tensor:
                return i

        raise ValueError("TList.index(tensor): tensor not in list.")

    def _reset(self, tensors: list[torch.Tensor]) -> None:
        "Renumber the keys to be `tensors`."

        for key in list(self.data.keys()):
            del self.data[key]

        self.extend(tensors)

    @classmethod
    def from_tensors(cls, tensors: cabc.Iterable[torch.Tensor] = (), /) -> typing.Self:
        tlist = cls(data=td.TensorDict({}, batch_size=[]), batch_size=[])
        tlist.extend(tensors)
        return tlist
