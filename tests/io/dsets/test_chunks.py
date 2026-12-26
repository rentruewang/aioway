# Copyright (c) AIoWay Authors - All Rights Reserved

import numpy as np
import pytest
import tensordict as td
import torch
from torch import testing as tt

from aioway.io import ChunkDset
from aioway.t import not_null_tspec


def _chunks() -> list[torch.Tensor]:
    # Uneven last chunk.
    return [torch.arange(3.0), torch.arange(3.0, 6.0), torch.arange(6.0, 7.0)]


@pytest.fixture
def dset() -> ChunkDset:
    return ChunkDset(_chunks(), not_null_tspec())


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
    dset = ChunkDset(chunks, not_null_tspec())
    out = dset.__getitems__(np.array([1, 5]))
    assert isinstance(out, tuple)
    tt.assert_close(out, (torch.tensor([1.0, 5.0]), torch.tensor([10.0, 50.0])))


def test_tensordict_container():
    chunks = [td.TensorDict(a=c, batch_size=[len(c)]) for c in _chunks()]
    dset = ChunkDset(chunks, not_null_tspec())
    out = dset.__getitems__(np.array([6, 1, 4]))

    # Batch size works.
    assert out.batch_size == torch.Size([3])
    tt.assert_close(out["a"], torch.tensor([6.0, 1.0, 4.0]))


def test_tspec(dset: ChunkDset):
    assert dset.__tspec__ == not_null_tspec()
