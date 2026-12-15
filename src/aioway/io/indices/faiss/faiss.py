# Copyright (c) AIoWay Authors - All Rights Reserved

"`Index` backed by `faiss`."

import typing

import numpy as np
import torch
lazy import faiss

from aioway.io.indices.indices import Index, Metric

__all__ = ["FaissIndex"]


class FaissIndex(Index):
    "`Index` backed by `faiss`."

    def __init__(self, dim: int, metric: Metric = "l2", factory: str = "Flat") -> None:
        match metric:
            case "l2":
                m = faiss.METRIC_L2
            case "ip":
                m = faiss.METRIC_INNER_PRODUCT

        self._index = faiss.index_factory(dim, factory, m)

    @typing.override
    def __len__(self) -> int:
        return self._index.ntotal

    @property
    @typing.override
    def dim(self) -> int:
        return self._index.d

    @typing.override
    def add(self, x: torch.Tensor) -> None:
        x_np = _np(x)

        if not self._index.is_trained:
            self._index.train(x_np)

        self._index.add(x_np)

    @typing.override
    def search(self, q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        dist, idx = self._index.search(_np(q), k)
        return torch.from_numpy(dist), torch.from_numpy(idx)


def _np(x: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
