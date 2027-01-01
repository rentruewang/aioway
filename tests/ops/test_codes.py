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
    thunk,
    train_step_thunk,
    value_thunk,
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


def _x():
    return func_input_thunk(Param("x"), not_null_tspec())


@pytest.mark.parametrize(
    "module, code",
    [
        (nn.Linear(4, 8), "Linear(in_features=4, out_features=8, bias=True)"),
        (nn.Sequential(nn.ReLU(), nn.Tanh()), "Sequential(ReLU(), Tanh())"),
    ],
    ids=["linear", "seq"],
)
def test_module_config(module, code):
    "Modules print their config."
    assert f" = {code}\n" in str(func_from_thunk(call_thunk(module, (_x(),))))


def test_nested_class():
    "A `Func` called twice is 1 class, before its use."
    inner = func_from_thunk(call_thunk(nn.Linear(4, 8), (_x(),)))
    code = str(func_from_thunk(thunk(inner, thunk(inner, _x()))))

    # Once, before it's used.
    assert code.count("class Func_1(") == 1
    assert code.index("class Func_1(") < code.index("self.func_1 = Func_1()")
    exec(code, {"nn": nn, "Linear": nn.Linear})


def test_optimizer_param():
    "Optimizers are `__init__` parameters."
    _, [_, _, step, _] = _effects()
    code = str(func_from_thunk(step))
    assert "def __init__(self, sgd_1):" in code


@pytest.mark.parametrize(
    "value, code",
    [(3, "3"), (torch.ones(2), "torch.tensor(..., shape=(2,), dtype=torch.float32)")],
    ids=["int", "tensor"],
)
def test_value(value, code):
    "Values print as is, tensors as `torch.tensor`."
    func = func_from_thunk(call_thunk(torch.add, (_x(), value_thunk(value))))
    assert f" = {code}\n" in str(func)
