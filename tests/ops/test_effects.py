# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn, optim
from torch import testing as tt

from aioway.ops import BackwardOp, CallOp, StepOp, TensorOp, TrainStepOp
from aioway.t import UnitDomain


@pytest.fixture
def model():
    return nn.Linear(3, 2)


def loss_of(model: nn.Module) -> CallOp:
    x = TensorOp(torch.rand(4, 3))
    return CallOp(lambda x: model(x).pow(2).sum(), (x,), {})


def params_of(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def test_backward_sets_grads(model):
    assert BackwardOp(loss_of(model), model)() is None
    assert all(p.grad is not None for p in model.parameters())


def test_backward_does_not_accumulate(model):
    loss = loss_of(model)

    BackwardOp(loss, model)()
    first = [p.grad.clone() for p in model.parameters()]

    BackwardOp(loss, model)()
    second = [p.grad.clone() for p in model.parameters()]

    for f, s in zip(first, second):
        tt.assert_close(f, s)


def test_step_updates_weights(model):
    before = params_of(model)
    backward = BackwardOp(loss_of(model), model)

    assert StepOp(backward, optim.SGD(model.parameters(), lr=0.1))() is None

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)


def test_train_step_updates_weights(model):
    before = params_of(model)

    assert (
        TrainStepOp(loss_of(model), model, optim.SGD(model.parameters(), lr=0.1))()
        is None
    )

    for b, a in zip(before, params_of(model)):
        assert not torch.equal(b, a)


def test_effects_are_unit(model):
    opt = optim.SGD(model.parameters(), lr=0.1)
    backward = BackwardOp(loss_of(model), model)

    assert backward.__domain__ == UnitDomain()
    assert StepOp(backward, opt).__domain__ == UnitDomain()
    assert TrainStepOp(loss_of(model), model, opt).__domain__ == UnitDomain()
