# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import math
import typing

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.ops import AccuracyOp, Op, OpDomainMismatch, ScoreOp, TensorOp, ValueOp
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
from aioway.t import FloatTensorDomain, IntTensorDomain, TensorDomain

# Layers ====


def _tensor(*shape: int) -> TensorOp:
    return TensorOp(torch.randn(*shape))


def _ops():
    yield LinearOp(nn.Linear(4, 3), _tensor(8, 4))
    yield SameShapeOp(nn.ReLU(), _tensor(8, 4))
    yield ViewOp(nn.Flatten(), _tensor(8, 2, 3))
    yield EmbeddingOp(nn.Embedding(10, 4), TensorOp(torch.randint(0, 10, (8,))))
    yield SoftmaxOp(nn.Softmax(dim=1), _tensor(8, 4))
    yield GridLayerOp(nn.Conv1d(3, 5, kernel_size=3), _tensor(8, 3, 16))


@pytest.fixture(params=_ops(), ids=lambda op: type(op).__name__)
def op(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def softmax_op() -> SoftmaxOp:
    return SoftmaxOp(nn.Softmax(dim=1), _tensor(8, 4))


class TestUnary:
    "Layers of one input."

    def test_call(self, op):
        tt.assert_close(op(), op.module(op.input()))

    def test_nn(self, op):
        assert op.net is op.module

    def test_deps(self, op):
        assert op.__deps__ == (op.input,)

    def test_softmax_dim(self, softmax_op: SoftmaxOp):
        assert softmax_op.dim == 1


# Scores ====


class _TypedTensorOp(Op[torch.Tensor]):
    "A tensor with a given domain, standing in for an `Op` whose domain is specific."

    tensor: torch.Tensor
    domain: TensorDomain

    @property
    @typing.override
    def __required_domains__(self) -> list:
        return []

    @typing.override
    def _infer_domain(self) -> TensorDomain:
        return self.domain

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.tensor

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()


def _floats(x: torch.Tensor) -> _TypedTensorOp:
    return _TypedTensorOp(x, FloatTensorDomain())


def _ints(x: torch.Tensor) -> _TypedTensorOp:
    return _TypedTensorOp(x, IntTensorDomain())


def _randn(*shape: int) -> _TypedTensorOp:
    return _floats(torch.randn(*shape))


def _bits(*shape: int) -> _TypedTensorOp:
    return _floats(torch.randint(0, 2, shape).float())


def _classes(size: int, num_classes: int) -> _TypedTensorOp:
    return _ints(torch.randint(0, num_classes, (size,)))


def _scores():
    yield SameShapeLossOp(nn.MSELoss(), _randn(8, 4), _randn(8, 4))
    yield SameShapeLossOp(nn.BCEWithLogitsLoss(), _randn(8, 4), _bits(8, 4))
    yield ClassLossOp(nn.CrossEntropyLoss(), _randn(8, 3), _classes(8, 3))
    yield AccuracyOp(_randn(8, 3), _classes(8, 3))


@pytest.fixture(params=_scores(), ids=lambda score: type(score).__name__)
def score(request: pytest.FixtureRequest) -> ScoreOp:
    return request.param


@pytest.fixture(
    params=[nn.MSELoss(), nn.L1Loss(), nn.HuberLoss(), nn.SmoothL1Loss()],
    ids=lambda module: type(module).__name__,
)
def regression_loss(request: pytest.FixtureRequest) -> nn.Module:
    return request.param


def _replace_first_input(score: ScoreOp, op: Op) -> ScoreOp:
    "Rebuild `score` with its first `Op` input replaced, which rechecks the domains."

    fields = dcls.fields(score)
    first = next(f.name for f in fields if isinstance(getattr(score, f.name), Op))
    return dcls.replace(score, **{first: op})


class TestLoss:
    "Losses (and `AccuracyOp`), scores of an input and a target."

    def test_score_is_a_number(self, score: ScoreOp):
        assert score().shape == ()

    def test_any_input(self, score: ScoreOp):
        # `ANY` is a super domain: accepted.
        _replace_first_input(score, ValueOp(torch.randn(8, 4)))

    def test_generic_tensor_input(self, score: ScoreOp):
        # `TensorDomain` is the fallback: accepted until the domain is inferred.
        _replace_first_input(score, TensorOp(torch.randn(8, 4)))

    def test_int_input_for_float(self, score: ScoreOp):
        with pytest.raises(OpDomainMismatch):
            _replace_first_input(score, _ints(torch.randint(0, 3, (8, 4))))

    def test_regression_loss_zero_on_target(self, regression_loss: nn.Module):
        x = torch.randn(8, 4)
        op = SameShapeLossOp(regression_loss, _floats(x), _floats(x.clone()))
        tt.assert_close(op(), torch.tensor(0.0))

    def test_cross_entropy_uniform(self):
        logits = _floats(torch.zeros(8, 3))
        op = ClassLossOp(nn.CrossEntropyLoss(), logits, _classes(8, 3))
        tt.assert_close(op(), torch.tensor(math.log(3)))

    def test_accuracy_half(self):
        logits = _floats(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
        target = _ints(torch.tensor([0, 1]))
        tt.assert_close(AccuracyOp(logits, target)(), torch.tensor(0.5))
