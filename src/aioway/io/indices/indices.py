# Copyright (c) AIoWay Authors - All Rights Reserved

"The index protocol."

import typing

import torch

__all__ = ["Index", "Metric"]

type Metric = typing.Literal["l2", "ip"]


class Index(typing.Protocol):
    "A vector index, shaped like `faiss` / `hnswlib`."

    def __len__(self) -> int: ...

    @property
    def dim(self) -> int: ...

    def add(self, x: torch.Tensor) -> None:
        "Add vectors of shape `[n, dim]`."
        ...

    def search(self, q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        "Search queries of shape `[b, dim]`, returns `(dist, idx)`, both `[b, k]`."
        ...
