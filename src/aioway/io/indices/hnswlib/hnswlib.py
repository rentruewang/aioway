# Copyright (c) AIoWay Authors - All Rights Reserved

"`Index` backed by `hnswlib`."

import typing

import numpy as np
import torch
lazy import hnswlib

from aioway.io.indices.indices import Index, Metric

__all__ = ["HnswlibIndex"]


class HnswlibIndex(Index):
    "`Index` backed by `hnswlib`. Grows on `add`."

    def __init__(self, dim: int, metric: Metric = "l2", capacity: int = 1024) -> None:
        self._index = hnswlib.Index(space=metric, dim=dim)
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
