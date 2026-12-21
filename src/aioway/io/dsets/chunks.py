# Copyright (c) AIoWay Authors - All Rights Reserved

"`ChunkDset` (in memory, over chunks of tensor containers) and `OpDset` (lazy, `.materialize()` gives a `ChunkDset`)."

import numpy as np
import tensordict as td
import torch

from aioway._pytrees import DEFAULT_COLLATE, tree_leaves_typed, tree_map_only
from aioway._signs import BoundArgs
from aioway.ops import Op, check_tspecs
from aioway.t import TSpec, t_map_leaves

from .dsets import IdxDset, SinkDset

__all__ = ["ChunkDset", "OpDset"]

_TENSOR_TYPES = torch.Tensor, td.TensorDictBase


class ChunkDset(IdxDset, SinkDset):
    """
    In memory `IdxDset` over tensor container chunks, routing each index to its chunk.

    Conceptually, `torch.cat(chunks)` per leaf, without copying.
    But not backed by `TCat`, which holds 1 tensor / tensor container per chunk,
    but a chunk here is a pytree of them.
    """

    def __init__(self, chunks: list, tspec: TSpec) -> None:
        self._chunks = chunks
        self._tspec = tspec
        self._ends = np.cumsum([_cont_len(c) for c in chunks])

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    def __getitem__(self, index: int, /):
        # Normalizes negative indices, raises `IndexError` if out of range.
        index = range(len(self))[index]
        chunk = int(np.searchsorted(self._ends, index, side="right"))

        # Offset by previous end, except first chunk.
        start = int(self._ends[chunk - 1]) if chunk else 0
        offset = index - start
        return t_map_leaves(lambda t: t[offset], self._chunks[chunk])

    def __getitems__(self, index, /):
        return DEFAULT_COLLATE([self[int(i)] for i in index])

    @property
    def __tspec__(self) -> TSpec:
        return self._tspec

    def extend(self, batch, /) -> None:
        self._chunks.append(batch)
        self._ends = np.append(self._ends, len(self) + _cont_len(batch))

    @property
    def chunks(self) -> list:
        return self._chunks


def _cont_len(cont) -> int:
    return len(tree_leaves_typed(cont, *_TENSOR_TYPES)[0])


class OpDset(IdxDset):
    "The lazy output `Dset` of an `Op` (with a `__tspec_sign__`), computed per batch on access."

    def __init__(self, func: Op, bound: BoundArgs) -> None:
        if func.__tspec_sign__ is NotImplemented:
            raise TypeError(f"`{type(func)}` has no `__tspec_sign__`.")

        self._func = func
        self._bound = bound

        dsets = tree_leaves_typed(bound, IdxDset)
        if not dsets:
            raise ValueError("No `IdxDset` in the arguments.")

        if len(lengths := {len(d) for d in dsets}) != 1:
            raise ValueError(
                f"The lengths of the `Dset`s do not match. Got {lengths=}."
            )

        self._len = lengths.pop()

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int, /):
        # Batch size 1, then drop the batch dimension.
        out = self.__getitems__(np.asarray([index]))
        return t_map_leaves(lambda t: t[0], out)

    def __getitems__(self, index, /):
        batch = tree_map_only(IdxDset, lambda d: d.__getitems__(index), self._bound)

        with check_tspecs():
            return self.func(*batch.args, **batch.kwargs)

    @property
    def __tspec__(self) -> TSpec:
        return self.func.__tspec_sign__.return_annotation

    def materialize(self, batch_size: int) -> IdxDset:
        "Run every batch now, the eager version. Store the result in memory."

        indices = np.arange(len(self))
        sink = ChunkDset([], self.__tspec__)
        for i in range(0, len(self), batch_size):
            out = self.__getitems__(indices[i : i + batch_size])
            # On cpu to prevent oom.
            sink.extend(t_map_leaves(lambda t: t.cpu(), out))

        return sink

    @property
    def func(self) -> Op:
        return self._func

    @property
    def bound(self) -> BoundArgs:
        return self._bound
