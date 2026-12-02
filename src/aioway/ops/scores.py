# Copyright (c) AIoWay Authors - All Rights Reserved

"Scores: how bad (a loss) or how good (a metric) a prediction is."

import abc
import typing
from collections import abc as cabc

import torch

from aioway.t import ScoreTensorDomain

from .ops import ExprOp

__all__ = ["ScoreOp"]


class ScoreOp(ExprOp[torch.Tensor], abc.ABC):
    """
    How bad a prediction is (a loss), or how good (a metric): tensors in, a number out.
    """

    @typing.override
    def _infer_domain(self) -> ScoreTensorDomain:
        return ScoreTensorDomain()
