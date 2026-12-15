# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch
from torch import nn

from aioway.ops import InitError, MapInit, ModuleRebuilder, NnInit, TDictInit


@pytest.fixture
def weights():
    return {"weight": torch.full((4, 3), 2.0), "bias": torch.full((4,), 3.0)}


def test_copy(weights):
    new = ModuleRebuilder(MapInit(weights=weights))(nn.Linear(3, 4))

    assert torch.equal(new.weight, weights["weight"])
    assert torch.equal(new.bias, weights["bias"])


def test_tdict(weights):
    init = TDictInit(weights=td.TensorDict(weights, batch_size=[]))
    new = ModuleRebuilder(init)(nn.Linear(3, 4))

    assert torch.equal(new.weight, weights["weight"])
    assert torch.equal(new.bias, weights["bias"])


def test_dtype(weights):
    "Saved dtype is converted to the module's."

    weights = {k: v.double() for k, v in weights.items()}
    new = ModuleRebuilder(MapInit(weights=weights))(nn.Linear(3, 4))

    assert new.weight.dtype == torch.float32
    assert torch.all(new.weight == 2)


def test_missing(weights):
    del weights["bias"]

    with pytest.raises(InitError):
        ModuleRebuilder(MapInit(weights=weights))(nn.Linear(3, 4))


def test_default(weights):
    del weights["bias"]
    init = MapInit(weights=weights, default=NnInit.ones())
    new = ModuleRebuilder(init)(nn.Linear(3, 4))

    assert torch.all(new.weight == 2)
    assert torch.all(new.bias == 1)


def test_shape(weights):
    "Mismatched shape is an error, not a broadcast."

    weights["bias"] = torch.zeros(1)

    with pytest.raises(InitError):
        ModuleRebuilder(MapInit(weights=weights))(nn.Linear(3, 4))
