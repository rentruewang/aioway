# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import math

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.ops import Thunk, ValueOp, tensor_op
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
from aioway.t import ItemTSpec, float_tensor_tspec, int_tensor_tspec

# Layers ====


def _tensor(*shape: int) -> Thunk:
    return tensor_op(torch.randn(*shape)).thunk()


def _ops():
    yield LinearOp(nn.Linear(4, 3)).thunk(_tensor(8, 4))
    yield SameShapeOp(nn.ReLU()).thunk(_tensor(8, 4))
    yield ViewOp(nn.Flatten()).thunk(_tensor(8, 2, 3))
    yield EmbeddingOp(nn.Embedding(10, 4)).thunk(
        tensor_op(torch.randint(0, 10, (8,))).thunk()
    )
    yield SoftmaxOp(nn.Softmax(dim=1)).thunk(_tensor(8, 4))
    yield GridLayerOp(nn.Conv1d(3, 5, kernel_size=3)).thunk(_tensor(8, 3, 16))


@pytest.fixture(params=_ops(), ids=lambda op: type(op).__name__)
def op(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def softmax_op() -> Thunk:
    return SoftmaxOp(nn.Softmax(dim=1)).thunk(_tensor(8, 4))


class TestUnary:
    "Layers of one input."

    def test_call(self, op):
        (input,) = op.args
        tt.assert_close(op(), op.op.module(input()))

    def test_deps(self, op):
        assert op.__deps__ == op.args

    def test_softmax_dim(self, softmax_op: Thunk):
        assert isinstance(op := softmax_op.op, SoftmaxOp)
        assert op.dim == 1


# Scores ====


class _TypedTensorOp(ValueOp[torch.Tensor]):
    "A tensor with a given tspec, standing in for a `Thunk` whose tspec is specific."

    def __init__(self, tensor: torch.Tensor, tspec: ItemTSpec) -> None:
        super().__init__(tensor, typ=torch.Tensor)
        self.tspec = tspec


def _floats(x: torch.Tensor) -> Thunk:
    return _TypedTensorOp(x, float_tensor_tspec()).thunk()


def _ints(x: torch.Tensor) -> Thunk:
    return _TypedTensorOp(x, int_tensor_tspec()).thunk()


def _randn(*shape: int) -> Thunk:
    return _floats(torch.randn(*shape))


def _bits(*shape: int) -> Thunk:
    return _floats(torch.randint(0, 2, shape).float())


def _classes(size: int, num_classes: int) -> Thunk:
    return _ints(torch.randint(0, num_classes, (size,)))


def _scores():
    yield SameShapeLossOp(nn.MSELoss()).thunk(_randn(8, 4), _randn(8, 4))
    yield SameShapeLossOp(nn.BCEWithLogitsLoss()).thunk(_randn(8, 4), _bits(8, 4))
    yield ClassLossOp(nn.CrossEntropyLoss()).thunk(_randn(8, 3), _classes(8, 3))


@pytest.fixture(params=_scores(), ids=lambda score: type(score).__name__)
def score(request: pytest.FixtureRequest) -> Thunk:
    return request.param


@pytest.fixture(
    params=[nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(), nn.SmoothL1Loss()],
    ids=lambda module: type(module).__name__,
)
def regression_loss(request: pytest.FixtureRequest) -> nn.Module:
    return request.param


def _replace_first_input(score: Thunk, op: Thunk) -> Thunk:
    "Rebuild `score` with its first `Thunk` input replaced, which rechecks the tspecs."

    return dcls.replace(score, args=(op, *score.args[1:]))


class TestLoss:
    "Losses, scores of an input and a target."

    def test_score_is_a_number(self, score: Thunk):
        assert score().shape == ()

    def test_any_input(self, score: Thunk):
        # `ANY` is a super tspec: accepted.
        _replace_first_input(score, ValueOp(torch.randn(8, 4)).thunk())

    def test_generic_tensor_input(self, score: Thunk):
        # `tensor()` is the fallback: accepted until the tspec is inferred.
        _replace_first_input(score, tensor_op(torch.randn(8, 4)).thunk())

    def test_regression_loss_zero_on_target(self, regression_loss: nn.Module):
        x = torch.randn(8, 4)
        op = SameShapeLossOp(regression_loss).thunk(_floats(x), _floats(x.clone()))
        tt.assert_close(op(), torch.tensor(0.0))

    def test_cross_entropy_uniform(self):
        logits = _floats(torch.zeros(8, 3))
        op = ClassLossOp(nn.CrossEntropyLoss()).thunk(logits, _classes(8, 3))
        tt.assert_close(op(), torch.tensor(math.log(3)))
