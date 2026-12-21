# Copyright (c) AIoWay Authors - All Rights Reserved

"`SearchOp`: the nearest neighbors in an `Idx`."

import typing

import torch

from aioway.ops import Op, OpThunk, Thunk

from .idxs import Idx

__all__ = ["SearchOp", "search_thunk"]


class SearchOp(Op[tuple[torch.Tensor, torch.Tensor]]):
    """
    The `k` nearest neighbors of `query` in `idx` (filled by `create_idx`):
    `(query: float [b, dim]) -> (dist: float [b, k], idx: int [b, k])`.
    """

    def __init__(self, idx: Idx, k: int = 1) -> None:
        super().__init__()
        self.idx = idx
        self.k = k

    @typing.override
    def forward(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(query, self.k)


# Utilities ====


def search_thunk(
    idx: Idx, query: Thunk[torch.Tensor], k: int = 1
) -> OpThunk[tuple[torch.Tensor, torch.Tensor]]:
    "The `k` nearest neighbors of `query` in `idx`, as a `Thunk`."
    return SearchOp(idx, k).thunk(query)
