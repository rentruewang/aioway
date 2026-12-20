# Copyright (c) AIoWay Authors - All Rights Reserved

"Scores: how bad (a loss) or how good (a metric) a prediction is."

import abc

import torch

from .ops import Op

__all__ = ["ScoreOp"]


class ScoreOp(Op[torch.Tensor], abc.ABC):
    """
    How bad a prediction is (a loss), or how good (a metric): tensors in, a number out.
    """
