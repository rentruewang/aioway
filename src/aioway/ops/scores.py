# Copyright (c) AIoWay Authors - All Rights Reserved

"Scores: how bad (a loss) or how good (a metric) a prediction is."

import abc
import typing
from collections import abc as cabc

import torch

from aioway.t import (
    FloatTensorDomain,
    IntTensorDomain,
    NotNullDomain,
    ScoreTensorDomain,
)

from .ops import ExprOp, Op

__all__ = [
    "ScoreOp",
    "AccuracyOp",
]


class ScoreOp(ExprOp[torch.Tensor], abc.ABC):
    """
    How bad a prediction is (a loss), or how good (a metric): tensors in, a number out.
    """

    @typing.override
    def _infer_domain(self) -> ScoreTensorDomain:
        return ScoreTensorDomain()


class AccuracyOp(ScoreOp):
    """
    `(logits: float tensor, target: classes) -> fraction correct`.

    Reported and selected on, never differentiated: a loss stands in for it in training.
    """

    logits: Op[torch.Tensor]
    "The logits, classes on dim 1."

    target: Op[torch.Tensor]
    "The classes."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[NotNullDomain]:
        return [FloatTensorDomain(), IntTensorDomain()]

    @typing.override
    def execute(self) -> torch.Tensor:
        correct = self.logits().argmax(dim=1) == self.target()
        return correct.float().mean()
