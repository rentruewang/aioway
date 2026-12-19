# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ml import FaissIdx, HnswlibIdx, SearchThunk
from aioway.ops import TensorThunk
from aioway.t import (
    InvalidValueForTSpec,
    float_tensor_tspec,
    int_tensor_tspec,
    sized_tspec,
    tuple_tspec,
)


@pytest.fixture(
    params=[("faiss", FaissIdx), ("hnswlib", HnswlibIdx)], ids=["faiss", "hnswlib"]
)
def idx(request):
    mod, cls = request.param
    pytest.importorskip(mod)
    idx = cls(4)
    idx.add(torch.eye(4))
    return idx


def test_tspec(idx):
    op = SearchThunk(idx, TensorThunk(torch.eye(4)), k=2)
    assert op.__tspec__ == tuple_tspec(
        sized_tspec(2, inner=float_tensor_tspec()),
        sized_tspec(2, inner=int_tensor_tspec()),
    )


def test_call(idx):
    d, i = SearchThunk(idx, TensorThunk(torch.eye(4)[:2]))()
    assert d.shape == i.shape == (2, 1)
    assert i[:, 0].tolist() == [0, 1]


def test_bad_dim(idx):
    with pytest.raises(InvalidValueForTSpec):
        SearchThunk(idx, TensorThunk(torch.ones(2, 3)))()
