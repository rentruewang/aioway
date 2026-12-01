# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import functools
import operator
import typing
from collections import abc as cabc

import torch
from torch import ops

from aioway.t.sessions import Cost

from .faten import Faten

__all__ = [
    "Matmul",
    "BatchMatmul",
    "AddTensor",
    "AddScalar",
    "SubTensor",
    "SubScalar",
    "MulTensor",
    "MulScalar",
    "TrueDivTensor",
    "TrueDivScalar",
    "FloorDiv",
    "EqTensor",
    "EqScalar",
    "NeTensor",
    "NeScalar",
    "GeTensor",
    "GeScalar",
    "GtTensor",
    "GtScalar",
    "LeTensor",
    "LeScalar",
    "LtTensor",
    "LtScalar",
]

Scalar = int | float | bool


@typing.final
class Matmul(Faten):
    "`torch.ops` implementation for `torch.mm`."

    KEY = ops.aten.mm.default

    self: torch.Tensor
    mat2: torch.Tensor

    def ok(self) -> bool:
        return (
            True
            and self.self.ndim == self.mat2.ndim == 2
            and self.self.shape[1] == self.mat2.shape[0]
        )

    def forward(self):
        return torch.mm(self.self, self.mat2)

    def cost(self) -> Cost:
        return Cost(
            time=self.self.numel() * self.mat2.shape[-1],
            memory=self.self.numel() + self.mat2.numel(),
        )


@typing.final
class BatchMatmul(Faten):
    "`torch.ops` implementation for `torch.bmm`."

    KEY = ops.aten.bmm.default

    self: torch.Tensor
    mat2: torch.Tensor

    def ok(self) -> bool:
        return (
            True
            and self.self.ndim == self.mat2.ndim == 3
            and self.self.shape[0] == self.mat2.shape[0]
            and self.self.shape[2] == self.mat2.shape[1]
        )

    def forward(self):
        return torch.bmm(self.self, self.mat2)

    def cost(self) -> Cost:
        return Cost(
            time=self.self.numel() * self.mat2.shape[-1],
            memory=self.self.numel() + self.mat2.numel(),
        )


class _BinaryUFunc(Faten, abc.ABC):
    BINARY: typing.ClassVar[cabc.Callable[..., typing.Any]]

    self: torch.Tensor | Scalar
    other: torch.Tensor | Scalar

    @typing.override
    def ok(self) -> bool:
        return (
            False
            or isinstance(self.self, torch.Tensor)
            or isinstance(self.other, torch.Tensor)
        )

    def cost(self) -> Cost:
        numel = self._shape.numel()
        return Cost(time=numel, memory=numel * 2)

    @functools.cached_property
    @typing.no_type_check
    def _shape(self) -> torch.Size:
        self_is_tensor = isinstance(self.self, torch.Tensor)
        other_is_tensor = isinstance(self.other, torch.Tensor)

        match self_is_tensor, other_is_tensor:
            case True, True:
                return torch.broadcast_shapes(self.self.shape, self.other.shape)
            case True, False:
                return self.self.shape
            case False, True:
                return self.other.shape
            case _, _:
                raise RuntimeError("Not happening.")


class _Arith(_BinaryUFunc, abc.ABC):
    alpha: float = 1

    @typing.override
    def forward(self) -> torch.Tensor:
        return self.BINARY(self.self, self.other * self.alpha)


class _Compare(_BinaryUFunc, abc.ABC):
    @typing.override
    def forward(self) -> torch.Tensor:
        # No `alpha`, multiplying could turn `bool` into `int` and breaks it.
        return self.BINARY(self.self, self.other)


class AddTensor(_Arith):
    KEY = ops.aten.add.Tensor
    BINARY = operator.add


class AddScalar(_Arith):
    KEY = ops.aten.add.Scalar
    BINARY = operator.add


class SubTensor(_Arith):
    KEY = ops.aten.sub.Tensor
    BINARY = operator.sub


class SubScalar(_Arith):
    KEY = ops.aten.sub.Scalar
    BINARY = operator.sub


class MulTensor(_Arith):
    KEY = ops.aten.mul.Tensor
    BINARY = operator.mul


class MulScalar(_Arith):
    KEY = ops.aten.mul.Scalar
    BINARY = operator.mul


class TrueDivTensor(_Arith):
    KEY = ops.aten.div.Tensor
    BINARY = operator.truediv


class TrueDivScalar(_Arith):
    KEY = ops.aten.div.Scalar
    BINARY = operator.truediv


class FloorDiv(_Arith):
    KEY = ops.aten.floor_divide.default
    BINARY = operator.floordiv


class EqTensor(_Compare):
    KEY = ops.aten.eq.Tensor
    BINARY = operator.eq


class EqScalar(_Compare):
    KEY = ops.aten.eq.Scalar
    BINARY = operator.eq


class NeTensor(_Compare):
    KEY = ops.aten.ne.Tensor
    BINARY = operator.ne


class NeScalar(_Compare):
    KEY = ops.aten.ne.Scalar
    BINARY = operator.ne


class GeTensor(_Compare):
    KEY = ops.aten.ge.Tensor
    BINARY = operator.ge


class GeScalar(_Compare):
    KEY = ops.aten.ge.Scalar
    BINARY = operator.ge


class GtTensor(_Compare):
    KEY = ops.aten.gt.Tensor
    BINARY = operator.gt


class GtScalar(_Compare):
    KEY = ops.aten.gt.Scalar
    BINARY = operator.gt


class LeTensor(_Compare):
    KEY = ops.aten.le.Tensor
    BINARY = operator.le


class LeScalar(_Compare):
    KEY = ops.aten.le.Scalar
    BINARY = operator.le


class LtTensor(_Compare):
    KEY = ops.aten.lt.Tensor
    BINARY = operator.lt


class LtScalar(_Compare):
    KEY = ops.aten.lt.Scalar
    BINARY = operator.lt
