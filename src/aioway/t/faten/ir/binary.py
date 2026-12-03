# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import Binary, BinaryAlpha, BinaryScalar, BinaryTensor, Matmul

__all__ = [
    "FatenMmDefault",
    "FatenBmmDefault",
    "FatenAddmmDefault",
    "FatenAddTensor",
    "FatenAddScalar",
    "FatenSubTensor",
    "FatenSubScalar",
    "FatenMulTensor",
    "FatenMulScalar",
    "FatenDivTensor",
    "FatenDivScalar",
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
    "FatenLogicalXorDefault",
    "FatenLogicalAndDefault",
    "FatenLogicalOrDefault",
    "FatenDivTensorMode",
    "FatenDivScalarMode",
    "FatenWhereSelf",
    "FatenBitwiseAndScalar",
    "FatenBitwiseAndTensor",
    "FatenBitwiseOrScalar",
    "FatenBitwiseOrTensor",
    "FatenBitwiseXorScalar",
    "FatenBitwiseXorTensor",
    "FatenAtan2Out",
    "FatenAtan2Default",
    "FatenFmodScalar",
    "FatenFmodTensor",
    "FatenRemainderScalar",
    "FatenRemainderTensor",
    "FatenMaximumDefault",
    "FatenMinimumDefault",
    "FatenPowTensorTensor",
    "FatenPowScalar",
    "FatenPowTensorScalar",
]

# Linear algebra ====


class FatenMmDefault(Matmul):
    """
    `Tensor @ Tensor`, 2D.

    aten::mm(Tensor self, Tensor mat2) -> Tensor
    """

    OP = ops.aten.mm.default


class FatenBmmDefault(Matmul):
    """
    `Tensor @ Tensor`, batched 3D.

    aten::bmm(Tensor self, Tensor mat2) -> Tensor
    """

    OP = ops.aten.bmm.default


class FatenAddmmDefault(Faten):
    """
    aten::addmm(
        Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1
    ) -> Tensor
    """

    OP = ops.aten.addmm.default

    self: torch.Tensor
    mat1: torch.Tensor
    mat2: torch.Tensor
    _: dcls.KW_ONLY
    beta: Scalar = 1
    alpha: Scalar = 1


# Binary ====


class FatenAddTensor(BinaryAlpha):
    """
    `Tensor + Tensor`

    aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
    """

    OP = ops.aten.add.Tensor


class FatenAddScalar(BinaryAlpha):
    """
    `Tensor + Scalar`

    aten::add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor
    """

    OP = ops.aten.add.Scalar


class FatenSubTensor(BinaryAlpha):
    """
    `Tensor - Tensor`

    aten::sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
    """

    OP = ops.aten.sub.Tensor


class FatenSubScalar(BinaryAlpha):
    """
    `Tensor - Scalar`

    aten::sub.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor
    """

    OP = ops.aten.sub.Scalar


class FatenMulTensor(Binary):
    """
    `Tensor * Tensor`

    aten::mul.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.mul.Tensor


class FatenMulScalar(Binary):
    """
    `Tensor * Scalar`

    aten::mul.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.mul.Scalar


class FatenDivTensor(Binary):
    """
    `Tensor / Tensor`

    aten::div.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.div.Tensor


class FatenDivScalar(Binary):
    """
    `Tensor / Scalar`

    aten::div.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.div.Scalar


class FatenEqTensor(Binary):
    """
    `Tensor == Tensor`

    aten::eq.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.eq.Tensor


class FatenEqScalar(Binary):
    """
    `Tensor == Scalar`

    aten::eq.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.eq.Scalar


class FatenNeTensor(Binary):
    """
    `Tensor != Tensor`

    aten::ne.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.ne.Tensor


class FatenNeScalar(Binary):
    """
    `Tensor != Scalar`

    aten::ne.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.ne.Scalar


class FatenGeTensor(Binary):
    """
    `Tensor >= Tensor`

    aten::ge.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.ge.Tensor


class FatenGeScalar(Binary):
    """
    `Tensor >= Scalar`

    aten::ge.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.ge.Scalar


class FatenGtTensor(Binary):
    """
    `Tensor > Tensor`

    aten::gt.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.gt.Tensor


class FatenGtScalar(Binary):
    """
    `Tensor > Scalar`

    aten::gt.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.gt.Scalar


class FatenLeTensor(Binary):
    """
    `Tensor <= Tensor`

    aten::le.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.le.Tensor


class FatenLeScalar(Binary):
    """
    `Tensor <= Scalar`

    aten::le.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.le.Scalar


class FatenLtTensor(Binary):
    """
    `Tensor < Tensor`

    aten::lt.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.lt.Tensor


class FatenLtScalar(Binary):
    """
    `Tensor < Scalar`

    aten::lt.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.lt.Scalar


class FatenLogicalXorDefault(BinaryTensor):
    """
    aten::logical_xor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.logical_xor.default


class FatenLogicalAndDefault(BinaryTensor):
    """
    aten::logical_and(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.logical_and.default


class FatenLogicalOrDefault(BinaryTensor):
    """
    aten::logical_or(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.logical_or.default


class FatenDivTensorMode(Faten):
    """
    aten::div.Tensor_mode(Tensor self, Tensor other, *, str? rounding_mode) -> Tensor
    """

    OP = ops.aten.div.Tensor_mode

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    rounding_mode: str | None


class FatenDivScalarMode(Faten):
    """
    aten::div.Scalar_mode(Tensor self, Scalar other, *, str? rounding_mode) -> Tensor
    """

    OP = ops.aten.div.Scalar_mode

    self: torch.Tensor
    other: Scalar
    _: dcls.KW_ONLY
    rounding_mode: str | None


class FatenWhereSelf(Faten):
    """
    aten::where.self(Tensor condition, Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.where.self

    condition: torch.Tensor
    self: torch.Tensor
    other: torch.Tensor


class FatenBitwiseAndScalar(BinaryScalar):
    """
    aten::bitwise_and.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.bitwise_and.Scalar


class FatenBitwiseAndTensor(BinaryTensor):
    """
    aten::bitwise_and.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.bitwise_and.Tensor


class FatenBitwiseOrScalar(BinaryScalar):
    """
    aten::bitwise_or.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.bitwise_or.Scalar


class FatenBitwiseOrTensor(BinaryTensor):
    """
    aten::bitwise_or.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.bitwise_or.Tensor


class FatenBitwiseXorScalar(BinaryScalar):
    """
    aten::bitwise_xor.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.bitwise_xor.Scalar


class FatenBitwiseXorTensor(BinaryTensor):
    """
    aten::bitwise_xor.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.bitwise_xor.Tensor


class FatenAtan2Out(Faten):
    """
    aten::atan2.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)
    """

    OP = ops.aten.atan2.out

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    out: torch.Tensor


class FatenAtan2Default(BinaryTensor):
    """
    aten::atan2(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.atan2.default


class FatenFmodScalar(BinaryScalar):
    """
    aten::fmod.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.fmod.Scalar


class FatenFmodTensor(BinaryTensor):
    """
    aten::fmod.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.fmod.Tensor


class FatenRemainderScalar(BinaryScalar):
    """
    aten::remainder.Scalar(Tensor self, Scalar other) -> Tensor
    """

    OP = ops.aten.remainder.Scalar


class FatenRemainderTensor(BinaryTensor):
    """
    aten::remainder.Tensor(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.remainder.Tensor


class FatenMaximumDefault(BinaryTensor):
    """
    aten::maximum(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.maximum.default


class FatenMinimumDefault(BinaryTensor):
    """
    aten::minimum(Tensor self, Tensor other) -> Tensor
    """

    OP = ops.aten.minimum.default


class FatenPowTensorTensor(Faten):
    """
    aten::pow.Tensor_Tensor(Tensor self, Tensor exponent) -> Tensor
    """

    OP = ops.aten.pow.Tensor_Tensor

    self: torch.Tensor
    exponent: torch.Tensor


class FatenPowScalar(Faten):
    """
    aten::pow.Scalar(Scalar self, Tensor exponent) -> Tensor
    """

    OP = ops.aten.pow.Scalar

    self: Scalar
    exponent: torch.Tensor


class FatenPowTensorScalar(Faten):
    """
    aten::pow.Tensor_Scalar(Tensor self, Scalar exponent) -> Tensor
    """

    OP = ops.aten.pow.Tensor_Scalar

    self: torch.Tensor
    exponent: Scalar
