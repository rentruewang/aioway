# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.cc.emits import float_list_tspec, int_list_tspec
from aioway.contrib.discovery import batch_tspec, iter_tspec
from aioway.t import (
    dtype_tspec,
    float_tensor_tspec,
    int_tensor_tspec,
    sized_tspec,
    tdict_tspec,
    tensor_tspec,
)

BOOL = tensor_tspec() & dtype_tspec(torch.bool)


@pytest.mark.parametrize(
    "tensor, tspec",
    [
        (torch.rand(4), float_tensor_tspec()),
        (torch.rand(4, 3, 2), float_list_tspec(3, 2)),
        (torch.arange(4), int_tensor_tspec()),
        (torch.zeros(4, 3, dtype=torch.long), int_list_tspec(3)),
        (torch.zeros(4, 3, dtype=torch.bool), sized_tspec(3, inner=BOOL)),
    ],
)
def test_tensor(tensor, tspec):
    assert batch_tspec(tensor) == tspec


def test_tensordict():
    tdict = td.TensorDict(x=torch.rand(4, 3), y=torch.arange(4), batch_size=[4])
    assert batch_tspec(tdict) == tdict_tspec(
        {"x": float_list_tspec(3), "y": int_tensor_tspec()}
    )


def test_unknown():
    assert batch_tspec("not data") is NotImplemented


def test_stream():
    stream = [torch.rand(n, 3) for n in [2, 5, 7]]
    assert iter_tspec(stream) == float_list_tspec(3)

    with pytest.raises(ValueError):
        iter_tspec([torch.rand(2, 3), torch.rand(2, 4)])
