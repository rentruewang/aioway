# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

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


class FatenMmDefault(Faten):
    OP = ops.aten.mm.default

    self: torch.Tensor
    mat2: torch.Tensor


class FatenBmmDefault(Faten):
    OP = ops.aten.bmm.default

    self: torch.Tensor
    mat2: torch.Tensor


class FatenAddmmDefault(Faten):
    "`aten::addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor`"

    OP = ops.aten.addmm.default

    self: torch.Tensor
    mat1: torch.Tensor
    mat2: torch.Tensor
    _: dcls.KW_ONLY
    beta: Scalar = 1
    alpha: Scalar = 1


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


class FatenLogicalXorDefault(Faten):
    "`aten::logical_xor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.logical_xor.default

    self: torch.Tensor
    other: torch.Tensor


class FatenLogicalAndDefault(Faten):
    "`aten::logical_and(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.logical_and.default

    self: torch.Tensor
    other: torch.Tensor


class FatenLogicalOrDefault(Faten):
    "`aten::logical_or(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.logical_or.default

    self: torch.Tensor
    other: torch.Tensor


class FatenDivTensorMode(Faten):
    "`aten::div.Tensor_mode(Tensor self, Tensor other, *, str? rounding_mode) -> Tensor`"

    OP = ops.aten.div.Tensor_mode

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    rounding_mode: str | None


class FatenDivScalarMode(Faten):
    "`aten::div.Scalar_mode(Tensor self, Scalar other, *, str? rounding_mode) -> Tensor`"

    OP = ops.aten.div.Scalar_mode

    self: torch.Tensor
    other: Scalar
    _: dcls.KW_ONLY
    rounding_mode: str | None


class FatenWhereSelf(Faten):
    "`aten::where.self(Tensor condition, Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.where.self

    condition: torch.Tensor
    self: torch.Tensor
    other: torch.Tensor


class FatenBitwiseAndScalar(Faten):
    "`aten::bitwise_and.Scalar(Tensor self, Scalar other) -> Tensor`"

    OP = ops.aten.bitwise_and.Scalar

    self: torch.Tensor
    other: Scalar


class FatenBitwiseAndTensor(Faten):
    "`aten::bitwise_and.Tensor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.bitwise_and.Tensor

    self: torch.Tensor
    other: torch.Tensor


class FatenBitwiseOrScalar(Faten):
    "`aten::bitwise_or.Scalar(Tensor self, Scalar other) -> Tensor`"

    OP = ops.aten.bitwise_or.Scalar

    self: torch.Tensor
    other: Scalar


class FatenBitwiseOrTensor(Faten):
    "`aten::bitwise_or.Tensor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.bitwise_or.Tensor

    self: torch.Tensor
    other: torch.Tensor


class FatenBitwiseXorScalar(Faten):
    "`aten::bitwise_xor.Scalar(Tensor self, Scalar other) -> Tensor`"

    OP = ops.aten.bitwise_xor.Scalar

    self: torch.Tensor
    other: Scalar


class FatenBitwiseXorTensor(Faten):
    "`aten::bitwise_xor.Tensor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.bitwise_xor.Tensor

    self: torch.Tensor
    other: torch.Tensor


class FatenAtan2Out(Faten):
    "`aten::atan2.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)`"

    OP = ops.aten.atan2.out

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    out: torch.Tensor


class FatenAtan2Default(Faten):
    "`aten::atan2(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.atan2.default

    self: torch.Tensor
    other: torch.Tensor


class FatenFmodScalar(Faten):
    "`aten::fmod.Scalar(Tensor self, Scalar other) -> Tensor`"

    OP = ops.aten.fmod.Scalar

    self: torch.Tensor
    other: Scalar


class FatenFmodTensor(Faten):
    "`aten::fmod.Tensor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.fmod.Tensor

    self: torch.Tensor
    other: torch.Tensor


class FatenRemainderScalar(Faten):
    "`aten::remainder.Scalar(Tensor self, Scalar other) -> Tensor`"

    OP = ops.aten.remainder.Scalar

    self: torch.Tensor
    other: Scalar


class FatenRemainderTensor(Faten):
    "`aten::remainder.Tensor(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.remainder.Tensor

    self: torch.Tensor
    other: torch.Tensor


class FatenMaximumDefault(Faten):
    "`aten::maximum(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.maximum.default

    self: torch.Tensor
    other: torch.Tensor


class FatenMinimumDefault(Faten):
    "`aten::minimum(Tensor self, Tensor other) -> Tensor`"

    OP = ops.aten.minimum.default

    self: torch.Tensor
    other: torch.Tensor


class FatenPowTensorTensor(Faten):
    "`aten::pow.Tensor_Tensor(Tensor self, Tensor exponent) -> Tensor`"

    OP = ops.aten.pow.Tensor_Tensor

    self: torch.Tensor
    exponent: torch.Tensor


class FatenPowScalar(Faten):
    "`aten::pow.Scalar(Scalar self, Tensor exponent) -> Tensor`"

    OP = ops.aten.pow.Scalar

    self: Scalar
    exponent: torch.Tensor


class FatenPowTensorScalar(Faten):
    "`aten::pow.Tensor_Scalar(Tensor self, Scalar exponent) -> Tensor`"

    OP = ops.aten.pow.Tensor_Scalar

    self: torch.Tensor
    exponent: Scalar
