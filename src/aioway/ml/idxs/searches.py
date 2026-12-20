# Copyright (c) AIoWay Authors - All Rights Reserved

"`SearchThunk`: the nearest neighbors in an `Idx`."

import typing

import torch

from aioway.ops import Thunk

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

    @typing.override
    def execute(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(self.query(), self.k)
