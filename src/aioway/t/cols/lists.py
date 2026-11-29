# Copyright (c) AIoWay Authors - All Rights Reserved

"A list of tensors."

import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway._pytrees import (
    PyTreeFlatten,
    PyTreeFlattenWithKey,
    PyTreeMixin,
    SequenceKey,
)

from .regs import register_tensor_container

__all__ = ["TList"]


@register_tensor_container
class TList(PyTreeMixin, cabc.MutableSequence[torch.Tensor]):
    """
    Conceptually, a `list[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = index and `val` is the tensor.

    Lookups (`in`, `index`, `count`, `remove`) are by identity.
    """

    def __init__(self, tensors: cabc.Iterable[torch.Tensor] = (), /) -> None:
        self._tdict = td.TensorDict()
        "The tensors, keyed by their index."

        self.extend(tensors)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)})"

    def __len__(self) -> int:
        return len(self._tdict.keys())

    def __iter__(self) -> cabc.Iterator[torch.Tensor]:
        for i in range(len(self)):
            yield self._tdict[str(i)]

    def __contains__(self, value: object) -> bool:
        return any(tensor is value for tensor in self)

    @typing.overload
    def __getitem__(self, i: int) -> torch.Tensor: ...

    @typing.overload
    def __getitem__(self, i: slice) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return type(self)(list(self)[i])

        return self._tdict[self._key(i)]

    def __setitem__(self, i, value) -> None:
        if isinstance(i, slice):
            tensors = list(self)
            tensors[i] = value
            self._reset(tensors)
            return

        self._tdict[self._key(i)] = value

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

        self._tdict[str(len(self))] = value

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

        for key in list(self._tdict.keys()):
            del self._tdict[key]

        self.extend(tensors)

    def _tree_flatten(self) -> PyTreeFlatten:
        return list(self), None

    def _tree_flatten_with_keys(self) -> PyTreeFlattenWithKey:
        key: typing.Any = SequenceKey
        return [(key(i), t) for i, t in enumerate(self)], None

    @classmethod
    def _tree_unflatten(cls, children: cabc.Iterable, context) -> typing.Self:
        return cls(children)
