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

__all__ = ["TDictList", "TList"]


class TDictList[T](cabc.MutableSequence[T]):
    """
    The `TList` where the field init is transparent.

    This is useful when we have to "bypass" the fact
    that `TList` is not transparent to `td.TensorClass`,
    exposing a `TList` interface while storing the data directly.

    `TList` uses this under the hood to the logic is not duplicate.
    """

    def __init__(self, tdict: td.TensorDictBase, /) -> None:
        self._tdict = tdict
        "The items, keyed by their index."

    @property
    def tdict(self) -> td.TensorDictBase:
        "The backing tensordict."

        return self._tdict

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)})"

    def __len__(self) -> int:
        return len(self._tdict.keys())

    def __iter__(self) -> cabc.Iterator[T]:
        for i in range(len(self)):
            yield self._tdict[str(i)]

    def __contains__(self, value: object) -> bool:
        return any(item is value for item in self)

    @typing.overload
    def __getitem__(self, i: int) -> T: ...

    @typing.overload
    def __getitem__(self, i: slice) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self._from_list(list(self)[i])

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

        items = list(self)
        del items[i]
        self._reset(items)

    def insert(self, index: int, value: T) -> None:
        "O(n)."

        items = list(self)
        items.insert(index, value)
        self._reset(items)

    def append(self, value: T) -> None:
        "O(1), the mixin calls `insert`."

        self._tdict[str(len(self))] = value

    def clear(self) -> None:
        "O(n), the mixin pops one at a time."

        self._reset([])

    def index(self, value: object, start: int = 0, stop: int | None = None) -> int:
        for i in range(len(self))[start:stop]:
            if self[i] is value:
                return i

        raise ValueError(f"{type(self).__name__}.index(value): value not in list.")

    def count(self, value: object) -> int:
        return sum(item is value for item in self)

    def _key(self, i: int) -> str:
        "Normalizes negative indices, raises `IndexError` if out of range."

        return str(range(len(self))[i])

    def _reset(self, items: list[T]) -> None:
        "Renumber the keys to be `items`."

        for key in list(self._tdict.keys()):
            del self._tdict[key]

        self.extend(items)

    def _from_list(self, items: list[T]) -> typing.Self:
        "A new list of the same type, with the same batch size and device."

        tdict = td.TensorDict(
            {str(i): item for i, item in enumerate(items)},
            batch_size=self._tdict.batch_size,
            device=self._tdict.device,
        )
        return type(self)(tdict)


@register_tensor_container
class TList(PyTreeMixin, TDictList[torch.Tensor]):
    """
    Conceptually, a `list[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = index and `val` is the tensor.

    Lookups (`in`, `index`, `count`, `remove`) are by identity.
    """

    def __init__(self, tensors: cabc.Iterable[torch.Tensor] = (), /) -> None:
        super().__init__(td.TensorDict())
        self.extend(tensors)

    @typing.override
    def _from_list(self, items: list[torch.Tensor]) -> typing.Self:
        return type(self)(items)

    def _tree_flatten(self) -> PyTreeFlatten:
        return list(self), None

    def _tree_flatten_with_keys(self) -> PyTreeFlattenWithKey:
        key: typing.Any = SequenceKey
        return [(key(i), t) for i, t in enumerate(self)], None

    @classmethod
    def _tree_unflatten(cls, children: cabc.Iterable, context) -> typing.Self:
        return cls(children)
