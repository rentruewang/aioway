# Copyright (c) AIoWay Authors - All Rights Reserved

"`SearchOp`: the nearest neighbors in an `Idx`."

import torch

from aioway.ops import Op

from .idxs import Idx

__all__ = ["SearchOp"]


class SearchOp(Op[tuple[torch.Tensor, torch.Tensor]]):
    """
    The `k` nearest neighbors of `query` in `idx`:
    `(query: float [b, dim]) -> (dist: float [b, k], idx: int [b, k])`.
    """

    def __init__(self, idx: Idx, k: int = 1) -> None:
        super().__init__()
        self.idx = idx
        "The index to search, filled by `create_idx`."

        self.k = k
        "The number of neighbors."

    def forward(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(query, self.k)
