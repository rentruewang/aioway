# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ml import FaissIdx, HnswlibIdx, SearchOp
from aioway.ops import TensorOp


@pytest.fixture(
    params=[("faiss", FaissIdx), ("hnswlib", HnswlibIdx)], ids=["faiss", "hnswlib"]
)
def idx(request):
    mod, cls = request.param
    pytest.importorskip(mod)
    idx = cls(4)
    idx.add(torch.eye(4))
    return idx


def test_call(idx):
    d, i = SearchOp(idx).thunk(TensorOp(torch.eye(4)[:2]).thunk())()
    assert d.shape == i.shape == (2, 1)
    assert i[:, 0].tolist() == [0, 1]
