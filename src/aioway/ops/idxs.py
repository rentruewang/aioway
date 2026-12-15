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
    tuple_domain,
)

from .ops import Op

# `aioway.io` imports `aioway.ops`.
lazy from aioway.io import Idx

__all__ = ["SearchOp"]


class SearchOp(Op[tuple[torch.Tensor, torch.Tensor]]):
    """
    The `k` nearest neighbors of `query` in `idx`:
    `(query: float tensor) -> (dist: float tensor, idx: int tensor)`.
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
        return [float_tensor_domain()]

    @typing.override
    def _infer_domain(self) -> TupleDomain:
        return tuple_domain(float_tensor_domain(), int_tensor_domain())

    @typing.override
    def execute(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.idx.search(self.query(), self.k)
