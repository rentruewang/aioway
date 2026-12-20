# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway.ops import (
    RHS_RULES,
    BackwardOp,
    CallOp,
    ClipGradNormOp,
    RhsItem,
    StepOp,
    TrainStepOp,
    VarName,
    func_input,
)
from aioway.t import NotNullTSpec


def _effects():
    net = nn.Linear(2, 1)
    opt = optim.SGD(net.parameters(), lr=0.1)
    loss = CallOp(torch.sum).thunk(func_input("x", NotNullTSpec()))
    backward = BackwardOp(net).thunk(loss)
    return loss, [
        backward,
        ClipGradNormOp(net, 1.0).thunk(backward),
        StepOp(opt).thunk(backward),
        TrainStepOp(net, opt).thunk(loss),
    ]


@pytest.mark.parametrize("members", [VarName(), None], ids=["self", "no_self"])
@pytest.mark.parametrize("idx", range(4))
def test_effect_renders(members, idx):
    loss, effects = _effects()
    vars = VarName()
    vars[loss] = "loss"
    assert isinstance(RHS_RULES(RhsItem(effects[idx], vars, members)), str)
