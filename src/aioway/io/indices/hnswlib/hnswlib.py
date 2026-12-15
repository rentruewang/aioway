# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import numpy as np
import torch

from ..indices import Index, Metric

lazy import hnswlib

__all__ = ["HnswlibIndex"]


class HnswlibIndex(Index):
    "`Index` backed by `hnswlib`. Grows on `add`."

    def __init__(self, dim: int, metric: Metric = "l2", capacity: int = 1024) -> None:
        self._index: typing.Any = hnswlib.Index(space=metric, dim=dim)
        self._index.init_index(max_elements=capacity)

    @property
    @typing.override
    def dim(self) -> int:
        return self._index.dim

    @typing.override
    def __len__(self) -> int:
        return self._index.get_current_count()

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
