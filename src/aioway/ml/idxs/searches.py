# Copyright (c) AIoWay Authors - All Rights Reserved

"`SearchThunk`: the nearest neighbors in an `Idx`."

import typing
from collections import abc as cabc

import torch

from aioway.ops import Thunk
from aioway.t import (
    TSpec,
    TupleTSpec,
    float_tensor_tspec,
    int_tensor_tspec,
    sized_tspec,
    tuple_tspec,
)

from .idxs import Idx

__all__ = ["SearchThunk"]


class SearchThunk(Thunk[tuple[torch.Tensor, torch.Tensor]]):
    """
    The `k` nearest neighbors of `query` in `idx`:
    `(query: float [b, dim]) -> (dist: float [b, k], idx: int [b, k])`.
    """

    idx: Idx
    "The index to search, filled by `create_idx`."

    query: Thunk[torch.Tensor]
    "The `Thunk` producing the queries, `[b, dim]`."

    k: int = 1
    "The number of neighbors."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [sized_tspec(self.idx.dim, inner=float_tensor_tspec())]

    @typing.override
    def _infer_tspec(self) -> TupleTSpec:
        return tuple_tspec(
            sized_tspec(self.k, inner=float_tensor_tspec()),
            sized_tspec(self.k, inner=int_tensor_tspec()),
        )

    @typing.override
    def execute(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(self.query(), self.k)
