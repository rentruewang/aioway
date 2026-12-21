# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway._signs import call_param
from aioway.ops import (
    RHS_RULES,
    RhsItem,
    ThunkOp,
    VarName,
    backward_thunk,
    call_thunk,
    clip_grad_norm_thunk,
    dict_gather_thunk,
    func_input_thunk,
    step_thunk,
    train_step_thunk,
)
from aioway.t import NotNullTSpec


def _effects():
    net = nn.Linear(2, 1)
    opt = optim.SGD(net.parameters(), lr=0.1)
    loss = call_thunk(
        torch.sum, (func_input_thunk(call_param("x"), NotNullTSpec()),), {}
    )
    backward = backward_thunk(loss)
    return loss, [
        backward,
        clip_grad_norm_thunk(backward, opt, 1.0),
        step_thunk(backward, opt),
        train_step_thunk(loss, opt),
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
    func = ThunkOp(dict_gather_thunk(**ins))
    assert "return frozendict(a=a, b=b)" in str(func)

    one, two = torch.tensor(1), torch.tensor(2)
    assert dict(func(one, two)) == {"a": one, "b": two}
