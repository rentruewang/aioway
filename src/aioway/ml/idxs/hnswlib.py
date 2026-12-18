# Copyright (c) AIoWay Authors - All Rights Reserved

"`Idx` backed by `hnswlib`."

import typing

import numpy as np
import torch
lazy import hnswlib

from .idxs import Idx, IdxDist, IdxDistName

__all__ = ["HnswlibIdx"]


class HnswlibIdx(Idx):
    "`Idx` backed by `hnswlib`. Grows on `add`."

    def __init__(
        self, dim: int, metric: IdxDist | IdxDistName = "l2", capacity: int = 1024
    ) -> None:
        self._index = hnswlib.Index(space=IdxDist(metric).value, dim=dim)
        self._index.init_index(max_elements=capacity)

    @typing.override
    def __len__(self) -> int:
        return self._index.get_current_count()

    @property
    @typing.override
    def dim(self) -> int:
        return self._index.dim

    @typing.override
    def add(self, x: torch.Tensor) -> None:
        x_np = _np(x)

        if (need := len(self) + len(x_np)) > self._index.get_max_elements():
            self._index.resize_index(max(need, 2 * self._index.get_max_elements()))

        self._index.add_items(x_np)

    @typing.override
    def search(self, q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx, dist = self._index.knn_query(_np(q), k=k)
        return torch.from_numpy(dist), torch.from_numpy(idx.astype(np.int64))


def _np(x: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
