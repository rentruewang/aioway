# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import math
import typing

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.ops import OpThunk, Thunk, tensor_thunk, value_thunk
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
    return tensor_thunk(torch.randn(*shape))


def _ops():
    yield LinearOp(nn.Linear(4, 3)).thunk(_tensor(8, 4))
    yield SameShapeOp(nn.ReLU()).thunk(_tensor(8, 4))
    yield ViewOp(nn.Flatten()).thunk(_tensor(8, 2, 3))
    yield EmbeddingOp(nn.Embedding(10, 4)).thunk(
        tensor_thunk(torch.randint(0, 10, (8,)))
    )
    yield SoftmaxOp(nn.Softmax(dim=1)).thunk(_tensor(8, 4))
    yield GridLayerOp(nn.Conv1d(3, 5, kernel_size=3)).thunk(_tensor(8, 3, 16))


@pytest.fixture(params=_ops(), ids=lambda thunk: type(thunk.op).__name__)
def thunk(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def softmax_op() -> SoftmaxOp:
    return SoftmaxOp(nn.Softmax(dim=1))


class TestUnary:
    "Layers of one input."

    def test_call(self, thunk):
        [input] = thunk.args
        tt.assert_close(thunk(), thunk.op.func(input()))

    def test_sync(self, thunk):
        assert set(thunk.sync()) == set(thunk.op.func.parameters())

    def test_deps(self, thunk):
        assert thunk.__deps__ == thunk.args

    def test_unsupported(self):
        with pytest.raises(TypeError):
            LinearOp(nn.ReLU())

    def test_softmax_dim(self, softmax_op: SoftmaxOp):
        assert softmax_op.dim == 1


# Scores ====


class _TypedTensorThunk(Thunk[torch.Tensor]):
    "A tensor with a given tspec, standing in for a `Thunk` whose tspec is specific."

    tensor: torch.Tensor
    tspec: ItemTSpec

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.tensor

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()


def _floats(x: torch.Tensor) -> _TypedTensorThunk:
    return _TypedTensorThunk(x, float_tensor_tspec())


def _ints(x: torch.Tensor) -> _TypedTensorThunk:
    return _TypedTensorThunk(x, int_tensor_tspec())


def _randn(*shape: int) -> _TypedTensorThunk:
    return _floats(torch.randn(*shape))


def _bits(*shape: int) -> _TypedTensorThunk:
    return _floats(torch.randint(0, 2, shape).float())


def _classes(size: int, num_classes: int) -> _TypedTensorThunk:
    return _ints(torch.randint(0, num_classes, (size,)))


def _scores():
    yield SameShapeLossOp(nn.MSELoss()).thunk(_randn(8, 4), _randn(8, 4))
    yield SameShapeLossOp(nn.BCEWithLogitsLoss()).thunk(_randn(8, 4), _bits(8, 4))
    yield ClassLossOp(nn.CrossEntropyLoss()).thunk(_randn(8, 3), _classes(8, 3))


@pytest.fixture(params=_scores(), ids=lambda score: type(score.op).__name__)
def score(request: pytest.FixtureRequest) -> OpThunk:
    return request.param


@pytest.fixture(
    params=[nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(), nn.SmoothL1Loss()],
    ids=lambda module: type(module).__name__,
)
def regression_loss(request: pytest.FixtureRequest) -> nn.Module:
    return request.param


def _replace_first_input(score: OpThunk, thunk: Thunk) -> OpThunk:
    "Rebuild `score` with its first input replaced."
    return dcls.replace(score, args=(thunk, *score.args[1:]))


class TestLoss:
    "Losses, scores of an input and a target."

    def test_score_is_a_number(self, score: OpThunk):
        assert score().shape == ()

    def test_any_input(self, score: OpThunk):
        # `ANY` is a super tspec: accepted.
        _replace_first_input(score, value_thunk(torch.randn(8, 4)))

    def test_generic_tensor_input(self, score: OpThunk):
        # `tensor()` is the fallback: accepted until the tspec is inferred.
        _replace_first_input(score, tensor_thunk(torch.randn(8, 4)))

    def test_regression_loss_zero_on_target(self, regression_loss: nn.Module):
        x = torch.randn(8, 4)
        thunk = SameShapeLossOp(regression_loss).thunk(_floats(x), _floats(x.clone()))
        tt.assert_close(thunk(), torch.tensor(0.0))

    def test_cross_entropy_uniform(self):
        logits = _floats(torch.zeros(8, 3))
        thunk = ClassLossOp(nn.CrossEntropyLoss()).thunk(logits, _classes(8, 3))
        tt.assert_close(thunk(), torch.tensor(math.log(3)))
