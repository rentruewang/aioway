# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.cmds.nets import float_list_domain, int_list_domain
from aioway.contrib.discovery import batch_domain, iter_domain
from aioway.ops import (
    float_tensor_domain,
    int_tensor_domain,
    sized_domain,
    tdict_domain,
)


@pytest.mark.parametrize(
    "tensor, domain",
    [
        (torch.rand(4), float_tensor_domain()),
        (torch.rand(4, 3, 2), float_list_domain(3, 2)),
        (torch.arange(4), int_tensor_domain()),
        (torch.zeros(4, 3, dtype=torch.long), int_list_domain(3)),
        (torch.zeros(4, 3, dtype=torch.bool), sized_domain(3)),
    ],
)
def test_tensor(tensor, domain):
    assert batch_domain(tensor) == domain


def test_tensordict():
    tdict = td.TensorDict(x=torch.rand(4, 3), y=torch.arange(4), batch_size=[4])
    assert batch_domain(tdict) == tdict_domain(
        {"x": float_list_domain(3), "y": int_tensor_domain()}
    )


def test_unknown():
    assert batch_domain("not data") is NotImplemented


def test_stream():
    stream = [torch.rand(n, 3) for n in [2, 5, 7]]
    assert iter_domain(stream) == float_list_domain(3)

    with pytest.raises(ValueError):
        iter_domain([torch.rand(2, 3), torch.rand(2, 4)])
