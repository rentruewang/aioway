# Copyright (c) AIoWay Authors - All Rights Reserved

"Scores: how bad (a loss) or how good (a metric) a prediction is."

import abc
import typing

import torch

from aioway.t import ItemTSpec, float_tensor_tspec

from .ops import Thunk

__all__ = ["ScoreThunk"]


class ScoreThunk(Thunk[torch.Tensor], abc.ABC):
    """
    How bad a prediction is (a loss), or how good (a metric): tensors in, a number out.
    """

    @typing.override
    def _infer_tspec(self) -> ItemTSpec:
        return float_tensor_tspec()
