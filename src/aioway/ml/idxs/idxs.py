# Copyright (c) AIoWay Authors - All Rights Reserved

"The index protocol."

import enum
import typing

import torch

__all__ = ["Idx", "IdxDist", "IdxDistName"]


class IdxDist(enum.StrEnum):
    "The distance metric."

    L2 = "l2"
    IP = "ip"
    COSINE = "cosine"


type IdxDistName = typing.Literal["l2", "ip", "cosine"]
"The `IdxDist` as a string."


class Idx(typing.Protocol):
    "A vector index, shaped like `faiss` / `hnswlib`."

    def __len__(self) -> int: ...

    @property
    def dim(self) -> int: ...

    def add(self, x: torch.Tensor) -> None:
        "Add vectors of shape `[n, dim]`."
        ...

    def search(self, q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        "Search queries of shape `[b, dim]`, returns `(dist, idx)` (lower `dist` is nearer), both `[b, k]`."
        ...
