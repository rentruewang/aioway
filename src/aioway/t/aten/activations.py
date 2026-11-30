# Copyright (c) AIoWay Authors - All Rights Reserved

"Activation ops."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["Relu", "LeakyRelu", "Elu", "Gelu", "Hardtanh", "Sigmoid", "Softmax", "LogSoftmax"]


class _ActivationsBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _Unary(_ActivationsBase, abc.ABC):
    self: torch.Tensor


class _Softmax(_ActivationsBase, abc.ABC):
    self: torch.Tensor
    dim: int
    half_to_float: bool


class Relu(_Unary):
    KEY = ops.aten.relu.default


class LeakyRelu(_ActivationsBase):
    KEY = ops.aten.leaky_relu.default

    self: torch.Tensor
    negative_slope: Scalar = 0.01


class Elu(_ActivationsBase):
    KEY = ops.aten.elu.default

    self: torch.Tensor
    alpha: Scalar = 1
    scale: Scalar = 1
    input_scale: Scalar = 1


class Gelu(_ActivationsBase):
    KEY = ops.aten.gelu.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    approximate: str = 'none'


class Hardtanh(_ActivationsBase):
    KEY = ops.aten.hardtanh.default

    self: torch.Tensor
    min_val: Scalar = -1
    max_val: Scalar = 1


class Sigmoid(_Unary):
    KEY = ops.aten.sigmoid.default


class Softmax(_Softmax):
    KEY = ops.aten._softmax.default


class LogSoftmax(_Softmax):
    KEY = ops.aten._log_softmax.default
