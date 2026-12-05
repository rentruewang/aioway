# Copyright (c) AIoWay Authors - All Rights Reserved

"Convert an `OpFunc` to a function: input `Op`s take `Dset`s, the output is a `Dset`."

from collections import abc as cabc

import numpy as np
import tensordict as td
import torch

from aioway._pytrees import tree_leaves_typed, tree_map_only
from aioway._signs import BoundArgs
from aioway.io import IdxDset
from aioway.ops import OpFunc, OpFuncEnv, set_executor
from aioway.t import NotNullDomain, TArr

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
        chunks: list[torch.Tensor] = []
        for i in range(0, len(self), batch_size):
            out = self.__getitems__(indices[i : i + batch_size])
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"Output must be a tensor. Got {type(out)=}.")

            # On cpu to prevent oom.
            chunks.append(out.cpu())

        return _TArrDset(TArr(chunks), self.__domain__)

    @property
    def func(self) -> OpFunc:
        return self._func

    @property
    def bound(self) -> BoundArgs:
        return self._bound


class _TArrDset(IdxDset):
    "In memory `IdxDset` over a `TArr` (think of it as a non contiguous tensor)."

    def __init__(self, arr: TArr, domain: NotNullDomain) -> None:
        self._arr = arr
        self._domain = domain

    def __len__(self) -> int:
        return len(self._arr)

    def __getitem__(self, index: int, /) -> torch.Tensor:
        return self._arr[index]

    def __getitems__(self, index, /) -> torch.Tensor:
        return torch.stack([self._arr[int(i)] for i in index])

    @property
    def __domain__(self) -> NotNullDomain:
        return self._domain

    @property
    def arr(self) -> TArr:
        return self._arr
