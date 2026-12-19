# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway._signs import call_param
from aioway.ops import (
    RHS_RULES,
    BackwardThunk,
    CallThunk,
    ClipGradNormThunk,
    FuncInputThunk,
    RhsItem,
    StepThunk,
    TrainStepThunk,
    VarName,
)
from aioway.t import NotNullTSpec


def _effects():
    net = nn.Linear(2, 1)
    opt = optim.SGD(net.parameters(), lr=0.1)
    loss = CallThunk(
        torch.sum, (FuncInputThunk(param=call_param("x"), tspec=NotNullTSpec()),), {}
    )
    backward = BackwardThunk(loss, net)
    return loss, [
        backward,
        ClipGradNormThunk(backward, net, 1.0),
        StepThunk(backward, opt),
        TrainStepThunk(loss, net, opt),
    ]


@pytest.mark.parametrize("members", [VarName(), None], ids=["self", "no_self"])
@pytest.mark.parametrize("idx", range(4))
def test_effect_renders(members, idx):
    loss, effects = _effects()
    vars = VarName()
    vars[loss] = "loss"
    assert isinstance(RHS_RULES(RhsItem(effects[idx], vars, members)), str)
