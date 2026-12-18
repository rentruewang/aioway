# Copyright (c) AIoWay Authors - All Rights Reserved

"`Idx` backed by `faiss`."

import typing

import numpy as np
import torch
lazy import faiss

from .idxs import Idx, IdxDist, IdxDistName

__all__ = ["FaissIdx"]


class FaissIdx(Idx):
    "`Idx` backed by `faiss`."

    def __init__(
        self, dim: int, metric: IdxDist | IdxDistName = "l2", factory: str = "Flat"
    ) -> None:
        self._metric = IdxDist(metric)

        match self._metric:
            case IdxDist.L2:
                m = faiss.METRIC_L2
            case IdxDist.IP | IdxDist.COSINE:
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
        x_np = _np(self._norm(x))

        if not self._index.is_trained:
            self._index.train(x_np)

        self._index.add(x_np)

    @typing.override
    def search(self, q: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        dist, idx = self._index.search(_np(self._norm(q)), k)
        dist = torch.from_numpy(dist)

        # Similarity to distance, like `hnswlib`.
        if self._metric != IdxDist.L2:
            dist = 1 - dist

        return dist, torch.from_numpy(idx)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self._metric == IdxDist.COSINE:
            return torch.nn.functional.normalize(x, dim=-1)

        return x


def _np(x: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
