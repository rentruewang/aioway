# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ml import FaissIdx, HnswlibIdx, IdxDist


@pytest.fixture(
    params=[("faiss", FaissIdx), ("hnswlib", HnswlibIdx)], ids=["faiss", "hnswlib"]
)
def cls(request):
    mod, cls = request.param
    pytest.importorskip(mod)
    return cls


@pytest.fixture(params=list(IdxDist))
def dist(request):
    return request.param


def test_add(cls):
    idx = cls(4)
    idx.add(torch.randn(10, 4))
    assert len(idx) == 10
    assert idx.dim == 4


def test_search(cls, dist):
    x = torch.randn(20, 8)
    idx = cls(8, dist)
    idx.add(x)
    d, i = idx.search(x[:3], 2)
    assert d.shape == i.shape == (3, 2)
    assert (d[:, 0] <= d[:, 1]).all()


def test_search_self(cls):
    x = torch.randn(20, 8)
    idx = cls(8, "l2")
    idx.add(x)
    _, i = idx.search(x, 1)
    assert i[:, 0].tolist() == list(range(20))


def test_str_dist(cls):
    assert cls(4, "cosine") is not None


def test_bad_dist(cls):
    with pytest.raises(ValueError):
        cls(4, "bad")


def test_grow():
    pytest.importorskip("hnswlib")
    idx = HnswlibIdx(4, capacity=2)
    idx.add(torch.randn(5, 4))
    idx.add(torch.randn(5, 4))
    assert len(idx) == 10


def test_agree(dist):
    pytest.importorskip("faiss")
    pytest.importorskip("hnswlib")
    x, q = torch.randn(50, 8), torch.randn(3, 8)
    res = []
    for cls in FaissIdx, HnswlibIdx:
        idx = cls(8, dist)
        idx.add(x)
        res.append(idx.search(q, 3))
    (fd, fi), (hd, hi) = res
    assert torch.allclose(fd, hd, atol=1e-4)
    assert torch.equal(fi, hi)
