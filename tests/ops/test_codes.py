# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway._signs import call_param
from aioway.ops import (
    RHS_RULES,
    BackwardThunk,
    ClipGradNormThunk,
    OpFunc,
    RhsItem,
    StepThunk,
    TrainStepThunk,
    VarName,
    call_thunk,
    dict_gather_thunk,
    func_input_thunk,
)
from aioway.t import NotNullTSpec


def _effects():
    net = nn.Linear(2, 1)
    opt = optim.SGD(net.parameters(), lr=0.1)
    loss = call_thunk(
        torch.sum, (func_input_thunk(call_param("x"), NotNullTSpec()),), {}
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


def test_dict_gather_renders():
    ins = {k: func_input_thunk(call_param(k), NotNullTSpec()) for k in "ab"}
    func = OpFunc(dict_gather_thunk(**ins))
    assert "return frozendict(a=a, b=b)" in str(func)

    one, two = torch.tensor(1), torch.tensor(2)
    assert dict(func(one, two)) == {"a": one, "b": two}
