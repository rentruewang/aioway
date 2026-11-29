# Copyright (c) AIoWay Authors - All Rights Reserved

"A list of tensors."

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

__all__ = ["TList"]


@dcls.dataclass(eq=False)
class TList(cabc.MutableSequence[torch.Tensor]):
    """
    Conceptually, a `list[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = index and `val` is the tensor.

    Lookups (`in`, `index`, `count`, `remove`) are by identity.
    """

    data: td.TensorDict = dcls.field(default_factory=lambda: td.TensorDict())
    "The tensors, keyed by their index."

    def __len__(self) -> int:
        return len(self.data.keys())

    def __iter__(self) -> cabc.Iterator[torch.Tensor]:
        for i in range(len(self)):
            yield self.data[str(i)]

    def __contains__(self, value: object) -> bool:
        return any(tensor is value for tensor in self)

    @typing.overload
    def __getitem__(self, i: int) -> torch.Tensor: ...

    @typing.overload
    def __getitem__(self, i: slice) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self.from_tensors(list(self)[i])

        return self.data[self._key(i)]

    def __setitem__(self, i, value) -> None:
        if isinstance(i, slice):
            tensors = list(self)
            tensors[i] = value
            self._reset(tensors)
            return

        self.data[self._key(i)] = value

    def __delitem__(self, i: int | slice) -> None:
        "O(n)."

        tensors = list(self)
        del tensors[i]
        self._reset(tensors)

    def insert(self, index: int, value: torch.Tensor) -> None:
        "O(n)."

        tensors = list(self)
        tensors.insert(index, value)
        self._reset(tensors)

    def append(self, value: torch.Tensor) -> None:
        "O(1), the mixin calls `insert`."

        self.data[str(len(self))] = value

    def clear(self) -> None:
        "O(n), the mixin pops one at a time."

        self._reset([])

    def index(self, value: object, start: int = 0, stop: int | None = None) -> int:
        for i in range(len(self))[start:stop]:
            if self[i] is value:
                return i

        raise ValueError("TList.index(value): value not in list.")

    def count(self, value: object) -> int:
        return sum(tensor is value for tensor in self)

    def _key(self, i: int) -> str:
        "Normalizes negative indices, raises `IndexError` if out of range."

        return str(range(len(self))[i])

    def _reset(self, tensors: list[torch.Tensor]) -> None:
        "Renumber the keys to be `tensors`."

        for key in list(self.data.keys()):
            del self.data[key]

        self.extend(tensors)

    @classmethod
    def from_tensors(cls, tensors: cabc.Iterable[torch.Tensor] = (), /) -> typing.Self:
        tlist = cls()
        tlist.extend(tensors)
        return tlist
