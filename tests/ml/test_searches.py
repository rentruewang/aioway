# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ml import FaissIdx, HnswlibIdx, search_thunk
from aioway.ops import func_from_thunk, tensor_thunk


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
    d, i = func_from_thunk(search_thunk(idx, tensor_thunk(torch.eye(4)[:2])))()
    assert d.shape == i.shape == (2, 1)
    assert i[:, 0].tolist() == [0, 1]
