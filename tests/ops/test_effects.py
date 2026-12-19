# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim
from torch import testing as tt

from aioway.ops import BackwardThunk, CallThunk, StepThunk, TensorThunk, TrainStepThunk
from aioway.t import UnitTSpec


@pytest.fixture
def model():
    return nn.Linear(3, 2)


def loss_of(model: nn.Module) -> CallThunk:
    x = TensorThunk(torch.rand(4, 3))
    return CallThunk(lambda x: model(x).pow(2).sum(), (x,), {})


def params_of(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def test_backward_sets_grads(model):
    assert BackwardThunk(loss_of(model), model)() is None
    assert all(p.grad is not None for p in model.parameters())


def test_backward_no_accumulate(model):
    loss = loss_of(model)

    BackwardThunk(loss, model)()
    first = [p.grad.clone() for p in model.parameters()]

    BackwardThunk(loss, model)()
    second = [p.grad.clone() for p in model.parameters()]

    for f, s in zip(first, second):
        tt.assert_close(f, s)


def test_step_updates(model):
    before = params_of(model)
    backward = BackwardThunk(loss_of(model), model)

    assert StepThunk(backward, optim.SGD(model.parameters(), lr=0.1))() is None

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)


def test_train_step_updates(model):
    before = params_of(model)

    assert (
        TrainStepThunk(loss_of(model), model, optim.SGD(model.parameters(), lr=0.1))()
        is None
    )

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)


def test_effects_are_unit(model):
    opt = optim.SGD(model.parameters(), lr=0.1)
    backward = BackwardThunk(loss_of(model), model)

    assert backward.__tspec__ == UnitTSpec()
    assert StepThunk(backward, opt).__tspec__ == UnitTSpec()
    assert TrainStepThunk(loss_of(model), model, opt).__tspec__ == UnitTSpec()
