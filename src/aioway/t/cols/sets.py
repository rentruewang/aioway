# Copyright (c) AIoWay Authors - All Rights Reserved

"A set of tensors."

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

__all__ = ["TSet"]


@register_tensor_container
class TSet(PyTreeMixin, cabc.MutableSet[torch.Tensor]):
    """
    Conceptually, a `set[torch.Tensor]`.

    This is backed by a `td.TensorDict` where `key` = `str(id(val))` and `val` is the tensor.
    Iteration is in insertion order.
    """

    def __init__(self, tensors: cabc.Iterable[torch.Tensor] = (), /) -> None:
        self._tdict = td.TensorDict()
        "The tensors, keyed by their id."

        for tensor in tensors:
            self.add(tensor)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)})"

    def __len__(self) -> int:
        return len(self._tdict.keys())

    @property
    def shape(self) -> torch.Size:
        return self._tdict.batch_size

    def __iter__(self) -> cabc.Iterator[torch.Tensor]:
        values: typing.Any = self._tdict.values()
        return iter(values)

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, torch.Tensor):
            return False

        return _key(value) in self._tdict.keys()

    def add(self, value: torch.Tensor) -> None:
        self._tdict[_key(value)] = value

    def discard(self, value: torch.Tensor) -> None:
        if value in self:
            del self._tdict[_key(value)]

    def _tree_flatten(self) -> PyTreeFlatten:
        return list(self), None

    def _tree_flatten_with_keys(self) -> PyTreeFlattenWithKey:
        key: typing.Any = SequenceKey
        return [(key(i), t) for i, t in enumerate(self)], None

    @classmethod
    def _tree_unflatten(cls, children: cabc.Iterable, context) -> typing.Self:
        return cls(children)


def _key(tensor: torch.Tensor) -> str:
    return str(id(tensor))
