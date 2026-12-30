# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim

from aioway.ops import (
    StepOp,
    Thunk,
    backward_thunk,
    call_thunk,
    func_from_thunk,
    step_thunk,
    tensor_thunk,
    train_step_thunk,
)


@pytest.fixture
def model():
    return nn.Linear(3, 2)


def loss_of(model: nn.Module) -> Thunk:
    x = tensor_thunk(torch.rand(4, 3))
    return call_thunk(lambda x: model(x).pow(2).sum(), (x,), {})


def params_of(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def test_backward_sets_grads(model):
    assert func_from_thunk(backward_thunk(loss_of(model)))() is None
    assert all(p.grad is not None for p in model.parameters())


def test_step_sync(model):
    op = StepOp(optim.SGD(model.parameters(), lr=0.1))
    assert set(op.sync()) == set(model.parameters())


def test_step_resets_grads(model):
    backward = backward_thunk(loss_of(model))
    step = step_thunk(backward, optim.SGD(model.parameters(), lr=0.1))
    func_from_thunk(step)()
    assert all(p.grad is None for p in model.parameters())


def test_step_updates(model):
    before = params_of(model)
    backward = backward_thunk(loss_of(model))

    step = step_thunk(backward, optim.SGD(model.parameters(), lr=0.1))
    assert func_from_thunk(step)() is None

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)


def test_train_step_updates(model):
    before = params_of(model)

    step = train_step_thunk(loss_of(model), optim.SGD(model.parameters(), lr=0.1))
    assert func_from_thunk(step)() is None

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)
