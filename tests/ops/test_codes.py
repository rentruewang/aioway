# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway._signs import Param
from aioway.ops import (
    RHS_RULES,
    RhsItem,
    VarName,
    backward_thunk,
    call_thunk,
    clip_grad_norm_thunk,
    dict_gather_thunk,
    func_from_thunk,
    func_input_thunk,
    step_thunk,
    train_step_thunk,
)
from aioway.t import not_null_tspec


def _effects():
    net = nn.Linear(2, 1)
    opt = optim.SGD(net.parameters(), lr=0.1)
    loss = call_thunk(torch.sum, (func_input_thunk(Param("x"), not_null_tspec()),), {})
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
    ins = {k: func_input_thunk(Param(k), not_null_tspec()) for k in "ab"}
    func = func_from_thunk(dict_gather_thunk(**ins))
    assert "return frozendict(a=a, b=b)" in str(func)

    one, two = torch.tensor(1), torch.tensor(2)
    assert dict(func(one, two)) == {"a": one, "b": two}
