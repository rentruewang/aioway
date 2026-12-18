# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ml import FaissIdx, HnswlibIdx
from aioway.ops import SearchOp, TensorOp
from aioway.t import (
    InvalidValueForDomain,
    float_tensor_domain,
    int_tensor_domain,
    sized_domain,
    tuple_domain,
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


def test_domain(idx):
    op = SearchOp(idx, TensorOp(torch.eye(4)), k=2)
    assert op.__domain__ == tuple_domain(
        sized_domain(2, inner=float_tensor_domain()),
        sized_domain(2, inner=int_tensor_domain()),
    )


def test_call(idx):
    d, i = SearchOp(idx, TensorOp(torch.eye(4)[:2]))()
    assert d.shape == i.shape == (2, 1)
    assert i[:, 0].tolist() == [0, 1]


def test_bad_dim(idx):
    with pytest.raises(InvalidValueForDomain):
        SearchOp(idx, TensorOp(torch.ones(2, 3)))()
