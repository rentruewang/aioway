# Copyright (c) AIoWay Authors - All Rights Reserved

"A set of tensors."

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

__all__ = ["TSet"]


@dcls.dataclass(eq=False)
class TSet(cabc.MutableSet[torch.Tensor]):
    """
    Conceptually, a `set[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = `str(id(val))` and `val` is the tensor.
    Iteration is in insertion order.
    """

    data: td.TensorDict = dcls.field(default_factory=lambda: td.TensorDict())
    "The tensors, keyed by their id."

    def __len__(self) -> int:
        return len(self.data.keys())

    def __iter__(self) -> cabc.Iterator[torch.Tensor]:
        return iter(list(self.data.values()))

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, torch.Tensor):
            return False

        return _key(value) in self.data.keys()

    def add(self, value: torch.Tensor) -> None:
        self.data[_key(value)] = value

    def discard(self, value: torch.Tensor) -> None:
        if value in self:
            del self.data[_key(value)]

    @classmethod
    def _from_iterable(cls, it: cabc.Iterable[torch.Tensor]) -> typing.Self:
        "Used by the mixin methods, e.g. `|`, `&`, `-`."

        return cls.from_tensors(it)

    @classmethod
    def from_tensors(cls, tensors: cabc.Iterable[torch.Tensor] = (), /) -> typing.Self:
        "Deduplicates `tensors` by identity, keeping the first occurrence."

        tset = cls()

        for tensor in tensors:
            tset.add(tensor)

        return tset


def _key(tensor: torch.Tensor) -> str:
    return str(id(tensor))
