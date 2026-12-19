# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import math
import typing

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.ops import (
    OpTSpecMismatch,
    ScoreThunk,
    TensorThunk,
    Thunk,
    ValueThunk,
    strict_tspec_inference,
)
from aioway.ops.layers import (
    ClassLossThunk,
    EmbeddingThunk,
    GridLayerThunk,
    LinearThunk,
    SameShapeLossThunk,
    SameShapeThunk,
    SoftmaxThunk,
    ViewThunk,
)
from aioway.t import ItemTSpec, float_tensor_tspec, int_tensor_tspec

# Layers ====


def _tensor(*shape: int) -> TensorThunk:
    return TensorThunk(torch.randn(*shape))


def _ops():
    yield LinearThunk(nn.Linear(4, 3), _tensor(8, 4))
    yield SameShapeThunk(nn.ReLU(), _tensor(8, 4))
    yield ViewThunk(nn.Flatten(), _tensor(8, 2, 3))
    yield EmbeddingThunk(nn.Embedding(10, 4), TensorThunk(torch.randint(0, 10, (8,))))
    yield SoftmaxThunk(nn.Softmax(dim=1), _tensor(8, 4))
    yield GridLayerThunk(nn.Conv1d(3, 5, kernel_size=3), _tensor(8, 3, 16))


@pytest.fixture(params=_ops(), ids=lambda op: type(op).__name__)
def op(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def softmax_op() -> SoftmaxThunk:
    return SoftmaxThunk(nn.Softmax(dim=1), _tensor(8, 4))


class TestUnary:
    "Layers of one input."

    def test_call(self, op):
        tt.assert_close(op(), op.module(op.input()))

    def test_nn(self, op):
        assert op.net is op.module

    def test_deps(self, op):
        assert op.__deps__ == (op.input,)

    def test_softmax_dim(self, softmax_op: SoftmaxThunk):
        assert softmax_op.dim == 1


# Scores ====


class _TypedTensorThunk(Thunk[torch.Tensor]):
    "A tensor with a given tspec, standing in for an `Thunk` whose tspec is specific."

    tensor: torch.Tensor
    tspec: ItemTSpec

    @property
    @typing.override
    def __required_tspecs__(self) -> list:
        return []

    @typing.override
    def _infer_tspec(self) -> ItemTSpec:
        return self.tspec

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
    yield SameShapeLossThunk(nn.MSELoss(), _randn(8, 4), _randn(8, 4))
    yield SameShapeLossThunk(nn.BCEWithLogitsLoss(), _randn(8, 4), _bits(8, 4))
    yield ClassLossThunk(nn.CrossEntropyLoss(), _randn(8, 3), _classes(8, 3))


@pytest.fixture(params=_scores(), ids=lambda score: type(score).__name__)
def score(request: pytest.FixtureRequest) -> ScoreThunk:
    return request.param


@pytest.fixture(
    params=[nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(), nn.SmoothL1Loss()],
    ids=lambda module: type(module).__name__,
)
def regression_loss(request: pytest.FixtureRequest) -> nn.Module:
    return request.param


def _replace_first_input(score: ScoreThunk, op: Thunk) -> ScoreThunk:
    "Rebuild `score` with its first `Thunk` input replaced, which rechecks the tspecs."

    fields = dcls.fields(score)
    first = next(f.name for f in fields if isinstance(getattr(score, f.name), Thunk))
    return dcls.replace(score, **{first: op})


class TestLoss:
    "Losses, scores of an input and a target."

    def test_score_is_a_number(self, score: ScoreThunk):
        assert score().shape == ()

    def test_any_input(self, score: ScoreThunk):
        # `ANY` is a super tspec: accepted.
        _replace_first_input(score, ValueThunk(torch.randn(8, 4)))

    def test_generic_tensor_input(self, score: ScoreThunk):
        # `tensor()` is the fallback: accepted until the tspec is inferred.
        _replace_first_input(score, TensorThunk(torch.randn(8, 4)))

    def test_int_input_for_float(self, score: ScoreThunk):
        with strict_tspec_inference(), pytest.raises(OpTSpecMismatch):
            _replace_first_input(score, _ints(torch.randint(0, 3, (8, 4))))

    def test_regression_loss_zero_on_target(self, regression_loss: nn.Module):
        x = torch.randn(8, 4)
        op = SameShapeLossThunk(regression_loss, _floats(x), _floats(x.clone()))
        tt.assert_close(op(), torch.tensor(0.0))

    def test_cross_entropy_uniform(self):
        logits = _floats(torch.zeros(8, 3))
        op = ClassLossThunk(nn.CrossEntropyLoss(), logits, _classes(8, 3))
        tt.assert_close(op(), torch.tensor(math.log(3)))
