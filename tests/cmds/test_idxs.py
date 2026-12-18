# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch.utils import data as du

from aioway.cmds import create_idx
from aioway.io import DatasetIdxDset
from aioway.ml import FaissIdx, HnswlibIdx
from aioway.t import float_tensor_domain


class _Rows(du.Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index]

    def __getitems__(self, indices):
        return self.x[indices]


@pytest.fixture(
    params=[("faiss", FaissIdx), ("hnswlib", HnswlibIdx)], ids=["faiss", "hnswlib"]
)
def cls(request):
    mod, cls = request.param
    pytest.importorskip(mod)
    return cls


def test_create(cls):
    x = torch.randn(10, 4)
    dset = DatasetIdxDset(_Rows(x), float_tensor_domain(), collate_fn=lambda b: b)
    idx = create_idx(cls(4), dset, batch_size=3)
    assert len(idx) == 10
    _, i = idx.search(x, 1)
    assert i[:, 0].tolist() == list(range(10))
