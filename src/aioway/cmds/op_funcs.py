# Copyright (c) AIoWay Authors - All Rights Reserved

"Convert an `OpFunc` to a function: input `Op`s take `Dset`s, the output is a `Dset`."

from collections import abc as cabc

import numpy as np
import tensordict as td
import torch

from aioway._pytrees import (
    default_collate,
    tree_leaves,
    tree_leaves_typed,
    tree_map,
    tree_map_only,
)
from aioway._signs import BoundArgs
from aioway.io import IdxDset
from aioway.ops import OpFunc, OpFuncEnv, set_executor
from aioway.t import NotNullDomain, is_tensor_container

from .cmds import func_cmd

__all__ = ["op_cmd", "OpDset"]

_TENSOR_TYPES = torch.Tensor, td.TensorDictBase


@func_cmd()
def op_cmd(func: OpFunc) -> cabc.Callable[..., OpDset]:
    """
    The function of `func`, with the same name and signature.
    Each `Dset` argument is replaced by its batch (pytree replace), other arguments pass through.
    Calling it returns a lazy `OpDset`, use `OpDset.materialize` for the eager version.
    """

    def run(*args, **kwargs) -> OpDset:
        return OpDset(func, func.signature.bind(*args, **kwargs))

    run.__name__ = run.__qualname__ = func.__name__
    run.__doc__ = op_cmd.__doc__
    setattr(run, "__signature__", func.__signature__)
    return run


class OpDset(IdxDset):
    "The lazy output `Dset` of an `OpFunc`, computed per batch on access."

    def __init__(self, func: OpFunc, bound: BoundArgs) -> None:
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
        return tree_map_only(_TENSOR_TYPES, lambda t: t[0], out)

    def __getitems__(self, index, /):
        batch = tree_map_only(IdxDset, lambda d: d.__getitems__(index), self._bound)

        with set_executor(OpFuncEnv(batch)):
            return self.func.output()

    @property
    def __domain__(self) -> NotNullDomain:
        domain = self.func.output.__domain__
        assert isinstance(domain, NotNullDomain)
        return domain

    def materialize(self, batch_size: int) -> IdxDset:
        "Run every batch now, the eager version. Store the result in memory."

        indices = np.arange(len(self))
        chunks = []
        for i in range(0, len(self), batch_size):
            out = self.__getitems__(indices[i : i + batch_size])
            if not is_tensor_container(out):
                raise TypeError(f"Output must be a tensor container. Got {type(out)=}.")

            # On cpu to prevent oom.
            chunks.append(tree_map(lambda t: t.cpu(), out, is_leaf=_is_leaf))

        return ChunkDset(chunks, self.__domain__)

    @property
    def func(self) -> OpFunc:
        return self._func

    @property
    def bound(self) -> BoundArgs:
        return self._bound


class ChunkDset(IdxDset):
    "In memory `IdxDset` over tensor container chunks, routing each index to its chunk."

    def __init__(self, chunks: list, domain: NotNullDomain) -> None:
        self._chunks = chunks
        self._domain = domain
        self._ends = np.cumsum([_cont_len(c) for c in chunks])

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    def __getitem__(self, index: int, /):
        # Normalizes negative indices, raises `IndexError` if out of range.
        index = range(len(self))[index]
        chunk = int(np.searchsorted(self._ends, index, side="right"))
        offset = index - (int(self._ends[chunk - 1]) if chunk else 0)
        return tree_map(lambda t: t[offset], self._chunks[chunk], is_leaf=_is_leaf)

    def __getitems__(self, index, /):
        return default_collate([self[int(i)] for i in index])

    @property
    def __domain__(self) -> NotNullDomain:
        return self._domain


def _is_leaf(x: object) -> bool:
    # Index tensordicts as a whole, not leaf by leaf.
    return isinstance(x, _TENSOR_TYPES)


def _cont_len(cont) -> int:
    return len(tree_leaves(cont, is_leaf=_is_leaf)[0])
