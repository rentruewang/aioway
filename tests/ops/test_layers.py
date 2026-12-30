# Copyright (c) AIoWay Authors - All Rights Reserved

import math

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.ops import Thunk, func_from_thunk, tensor_thunk, thunk, value_thunk
from aioway.ops.layers import (
    ClassLossOp,
    EmbeddingOp,
    GridLayerOp,
    LinearOp,
    SameShapeLossOp,
    SameShapeOp,
    SoftmaxOp,
    ViewOp,
)

# Layers ====


def _tensor(*shape: int) -> Thunk:
    return tensor_thunk(torch.randn(*shape))


def _ops():
    yield thunk(LinearOp(nn.Linear(4, 3)), _tensor(8, 4))
    yield thunk(SameShapeOp(nn.ReLU()), _tensor(8, 4))
    yield thunk(ViewOp(nn.Flatten()), _tensor(8, 2, 3))
    yield thunk(
        EmbeddingOp(nn.Embedding(10, 4)), tensor_thunk(torch.randint(0, 10, (8,)))
    )
    yield thunk(SoftmaxOp(nn.Softmax(dim=1)), _tensor(8, 4))
    yield thunk(GridLayerOp(nn.Conv1d(3, 5, kernel_size=3)), _tensor(8, 3, 16))


@pytest.fixture(name="thunk", params=_ops(), ids=lambda t: type(t.op).__name__)
def _thunk(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def softmax_op() -> SoftmaxOp:
    return SoftmaxOp(nn.Softmax(dim=1))


class TestUnary:
    "Layers of one input."

    def test_call(self, thunk):
        [input] = thunk.args
        tt.assert_close(
            func_from_thunk(thunk)(), thunk.op.func(func_from_thunk(input)())
        )

    def test_sync(self, thunk):
        assert set(thunk.op.sync()) == set(thunk.op.func.parameters())

    def test_deps(self, thunk):
        assert thunk.__deps__ == thunk.args

    def test_unsupported(self):
        with pytest.raises(TypeError):
            LinearOp(nn.ReLU())

    def test_softmax_dim(self, softmax_op: SoftmaxOp):
        assert softmax_op.dim == 1


# Scores ====


def _randn(*shape: int) -> Thunk:
    return tensor_thunk(torch.randn(*shape))


def _bits(*shape: int) -> Thunk:
    return tensor_thunk(torch.randint(0, 2, shape).float())


def _classes(size: int, num_classes: int) -> Thunk:
    return tensor_thunk(torch.randint(0, num_classes, (size,)))


def _scores():
    yield thunk(SameShapeLossOp(nn.MSELoss()), _randn(8, 4), _randn(8, 4))
    yield thunk(SameShapeLossOp(nn.BCEWithLogitsLoss()), _randn(8, 4), _bits(8, 4))
    yield thunk(ClassLossOp(nn.CrossEntropyLoss()), _randn(8, 3), _classes(8, 3))


@pytest.fixture(params=_scores(), ids=lambda score: type(score.op).__name__)
def score(request: pytest.FixtureRequest) -> Thunk:
    return request.param


@pytest.fixture(
    params=[nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(), nn.SmoothL1Loss()],
    ids=lambda module: type(module).__name__,
)
def regression_loss(request: pytest.FixtureRequest) -> nn.Module:
    return request.param


def _replace_first_input(score: Thunk, first: Thunk) -> Thunk:
    "Rebuild `score` with its first input replaced."
    return thunk(score.op, first, *score.args[1:])


class TestLoss:
    "Losses, scores of an input and a target."

    def test_score_is_a_number(self, score: Thunk):
        assert func_from_thunk(score)().shape == ()

    def test_any_input(self, score: Thunk):
        # `ANY` is a super tspec: accepted.
        _replace_first_input(score, value_thunk(torch.randn(8, 4)))

    def test_generic_tensor_input(self, score: Thunk):
        # `tensor()` is the fallback: accepted until the tspec is inferred.
        _replace_first_input(score, tensor_thunk(torch.randn(8, 4)))

    def test_regression_loss_zero_on_target(self, regression_loss: nn.Module):
        x = torch.randn(8, 4)
        loss = thunk(
            SameShapeLossOp(regression_loss), tensor_thunk(x), tensor_thunk(x.clone())
        )
        tt.assert_close(func_from_thunk(loss)(), torch.tensor(0.0))

    def test_cross_entropy_uniform(self):
        logits = tensor_thunk(torch.zeros(8, 3))
        loss = thunk(ClassLossOp(nn.CrossEntropyLoss()), logits, _classes(8, 3))
        tt.assert_close(func_from_thunk(loss)(), torch.tensor(math.log(3)))
