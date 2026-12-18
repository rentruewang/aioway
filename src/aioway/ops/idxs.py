# Copyright (c) AIoWay Authors - All Rights Reserved

"`SearchOp`: the nearest neighbors in an `Idx`."

import typing
from collections import abc as cabc

import torch

from aioway.t import (
    Domain,
    TupleDomain,
    float_tensor_domain,
    int_tensor_domain,
    sized_domain,
    tuple_domain,
)

# `aioway.io` imports `aioway.ops`.
lazy from aioway.ml import Idx

from .ops import Op

__all__ = ["SearchOp"]


class SearchOp(Op[tuple[torch.Tensor, torch.Tensor]]):
    """
    The `k` nearest neighbors of `query` in `idx`:
    `(query: float [b, dim]) -> (dist: float [b, k], idx: int [b, k])`.
    """

    idx: Idx
    "The index to search, filled by `create_idx`."

    query: Op[torch.Tensor]
    "The `Op` producing the queries, `[b, dim]`."

    k: int = 1
    "The number of neighbors."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [sized_domain(self.idx.dim, inner=float_tensor_domain())]

    @typing.override
    def _infer_domain(self) -> TupleDomain:
        return tuple_domain(
            sized_domain(self.k, inner=float_tensor_domain()),
            sized_domain(self.k, inner=int_tensor_domain()),
        )

    @typing.override
    def execute(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(self.query(), self.k)
