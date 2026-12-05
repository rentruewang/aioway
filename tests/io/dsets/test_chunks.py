# Copyright (c) AIoWay Authors - All Rights Reserved

import numpy as np
import pytest
import torch
from torch import testing as tt

from aioway.io import ChunkDset
from aioway.t import NotNullDomain


def _chunks() -> list[torch.Tensor]:
    # Uneven last chunk.
    return [torch.arange(3.0), torch.arange(3.0, 6.0), torch.arange(6.0, 7.0)]


@pytest.fixture
def dset() -> ChunkDset:
    return ChunkDset(_chunks(), NotNullDomain())


def test_len(dset: ChunkDset):
    assert len(dset) == 7


@pytest.mark.parametrize("i", [0, 2, 3, 6, -1, -7])
def test_getitem(dset: ChunkDset, i: int):
    tt.assert_close(dset[i], torch.cat(_chunks())[i])


@pytest.mark.parametrize("i", [7, -8])
def test_getitem_out_of_range_raises(dset: ChunkDset, i: int):
    with pytest.raises(IndexError):
        dset[i]


def test_getitems_across_chunks(dset: ChunkDset):
    idx = np.array([6, 0, 4, 2])
    tt.assert_close(dset.__getitems__(idx), torch.cat(_chunks())[idx])


def test_tuple_container():
    chunks = [(c, c * 10) for c in _chunks()]
    dset = ChunkDset(chunks, NotNullDomain())
    out = dset.__getitems__(np.array([1, 5]))
    assert isinstance(out, tuple)
    tt.assert_close(out, (torch.tensor([1.0, 5.0]), torch.tensor([10.0, 50.0])))


def test_none_leaf():
    chunks = [(c, None) for c in _chunks()]
    dset = ChunkDset(chunks, NotNullDomain())
    tt.assert_close(dset[4][0], torch.tensor(4.0))
    assert dset[4][1] is None
    values, nothing = dset.__getitems__(np.array([1, 5]))
    tt.assert_close(values, torch.tensor([1.0, 5.0]))
    assert nothing is None


def test_domain(dset: ChunkDset):
    assert dset.__domain__ == NotNullDomain()
