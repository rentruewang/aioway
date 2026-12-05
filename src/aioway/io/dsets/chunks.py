# Copyright (c) AIoWay Authors - All Rights Reserved

"An in memory `IdxDset` over chunks of tensor containers."

import numpy as np
import tensordict as td
import torch

from aioway._pytrees import DEFAULT_COLLATE, tree_leaves_typed, tree_map_only
from aioway.t import NotNullDomain

from .dsets import IdxDset

__all__ = ["ChunkDset"]

_TENSOR_TYPES = torch.Tensor, td.TensorDictBase


class ChunkDset(IdxDset):
    """
    In memory `IdxDset` over tensor container chunks, routing each index to its chunk.
    Conceptually, `torch.cat(chunks)` per leaf, without copying.
    """

    def __init__(self, chunks: list, domain: NotNullDomain) -> None:
        self._chunks = chunks
        self._domain = domain
        self._ends = np.cumsum([_cont_len(c) for c in chunks])

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    def __getitem__(self, index: int, /):
        # Normalizes negative indices, raises `IndexError` if out of range.
        index = range(len(self))[index]
        chunk = int(np.searchsorted(self._ends, index, side="right"))
        offset = index - (int(self._ends[chunk - 1]) if chunk else 0)
        return tree_map_only(_TENSOR_TYPES, lambda t: t[offset], self._chunks[chunk])

    def __getitems__(self, index, /):
        return DEFAULT_COLLATE([self[int(i)] for i in index])

    @property
    def __domain__(self) -> NotNullDomain:
        return self._domain

    @property
    def chunks(self) -> list:
        return self._chunks


def _cont_len(cont) -> int:
    # The first tensor leaf, `None` leaves have no length.
    return len(tree_leaves_typed(cont, *_TENSOR_TYPES)[0])
