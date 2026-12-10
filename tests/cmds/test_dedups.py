# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch
from torch import testing as tt

from aioway.cmds import Dedup
from aioway.io import IdxDset
from aioway.ops import NotNullDomain


class _Rows(IdxDset):
    "Rows of a tensor / tensordict as an `IdxDset`, indexed along the first dim."

    def __init__(self, data) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def __getitems__(self, idx):
        return self.data[torch.as_tensor(idx)]

    @property
    def __domain__(self):
        return NotNullDomain()


@pytest.fixture
def data():
    # 0, 1 repeated inside the first batch and across batches.
    return torch.tensor([[0, 0], [1, 1], [0, 0], [2, 2], [1, 1], [3, 3], [2, 2]])


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 10])
def test_unique_first_seen(data, batch_size):
    out = torch.cat(list(Dedup(_Rows(data), batch_size=batch_size)))
    tt.assert_close(out, torch.tensor([[0, 0], [1, 1], [2, 2], [3, 3]]))


def test_one_step_per_batch(data):
    it = Dedup(_Rows(data), batch_size=3)
    assert it.__length_hint__() == 3
    assert [len(b) for b in it] == [2, 2, 0]
    assert it.__length_hint__() == 0


def test_no_duplicates(data):
    out = torch.cat(list(Dedup(_Rows(data[:2]), batch_size=1)))
    tt.assert_close(out, data[:2])


def test_tensordict():
    data = td.TensorDict(
        x=torch.tensor([0, 1, 0, 1]), y=torch.tensor([0, 1, 0, 2]), batch_size=[4]
    )
    out = td.cat(list(Dedup(_Rows(data), batch_size=2)))
    tt.assert_close(out["x"], torch.tensor([0, 1, 1]))
    tt.assert_close(out["y"], torch.tensor([0, 1, 2]))
