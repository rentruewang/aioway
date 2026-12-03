# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch import ops

from .faten import Faten, Scalar

__all__ = [
    "FatenMmDefault",
    "FatenBmmDefault",
    "FatenAddTensor",
    "FatenAddScalar",
    "FatenSubTensor",
    "FatenSubScalar",
    "FatenMulTensor",
    "FatenMulScalar",
    "FatenDivTensor",
    "FatenDivScalar",
    "FatenFloorDivideDefault",
    "FatenEqTensor",
    "FatenEqScalar",
    "FatenNeTensor",
    "FatenNeScalar",
    "FatenGeTensor",
    "FatenGeScalar",
    "FatenGtTensor",
    "FatenGtScalar",
    "FatenLeTensor",
    "FatenLeScalar",
    "FatenLtTensor",
    "FatenLtScalar",
]

# Linear algebra ====


class FatenMmDefault(Faten):
    OP = ops.aten.mm.default

    self: torch.Tensor
    mat2: torch.Tensor


class FatenBmmDefault(Faten):
    OP = ops.aten.bmm.default

    self: torch.Tensor
    mat2: torch.Tensor


# Binary ====


class _Binary(Faten):
    self: torch.Tensor | Scalar
    other: torch.Tensor | Scalar


class _BinaryAlpha(_Binary):
    "`add` and `sub` have `alpha`, the other binary ops do not."

    alpha: Scalar = 1


class FatenAddTensor(_BinaryAlpha):
    OP = ops.aten.add.Tensor


class FatenAddScalar(_BinaryAlpha):
    OP = ops.aten.add.Scalar


class FatenSubTensor(_BinaryAlpha):
    OP = ops.aten.sub.Tensor


class FatenSubScalar(_BinaryAlpha):
    OP = ops.aten.sub.Scalar


class FatenMulTensor(_Binary):
    OP = ops.aten.mul.Tensor


class FatenMulScalar(_Binary):
    OP = ops.aten.mul.Scalar


class FatenDivTensor(_Binary):
    OP = ops.aten.div.Tensor


class FatenDivScalar(_Binary):
    OP = ops.aten.div.Scalar


class FatenFloorDivideDefault(_Binary):
    OP = ops.aten.floor_divide.default


class FatenEqTensor(_Binary):
    OP = ops.aten.eq.Tensor


class FatenEqScalar(_Binary):
    OP = ops.aten.eq.Scalar


class FatenNeTensor(_Binary):
    OP = ops.aten.ne.Tensor


class FatenNeScalar(_Binary):
    OP = ops.aten.ne.Scalar


class FatenGeTensor(_Binary):
    OP = ops.aten.ge.Tensor


class FatenGeScalar(_Binary):
    OP = ops.aten.ge.Scalar


class FatenGtTensor(_Binary):
    OP = ops.aten.gt.Tensor


class FatenGtScalar(_Binary):
    OP = ops.aten.gt.Scalar


class FatenLeTensor(_Binary):
    OP = ops.aten.le.Tensor


class FatenLeScalar(_Binary):
    OP = ops.aten.le.Scalar


class FatenLtTensor(_Binary):
    OP = ops.aten.lt.Tensor


class FatenLtScalar(_Binary):
    OP = ops.aten.lt.Scalar
