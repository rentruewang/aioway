# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of elementwise unary core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

__all__ = [
    "FatenAbsDefault",
    "FatenAcosDefault",
    "FatenAcoshDefault",
    "FatenAsinhDefault",
    "FatenAtanhDefault",
    "FatenAsinDefault",
    "FatenAtanDefault",
    "FatenBitwiseNotDefault",
    "FatenLogicalNotDefault",
    "FatenCeilDefault",
    "FatenClampDefault",
    "FatenClampTensor",
    "FatenCosDefault",
    "FatenCoshDefault",
    "FatenErfDefault",
    "FatenExpDefault",
    "FatenExpm1Default",
    "FatenFloorDefault",
    "FatenIsnanDefault",
    "FatenLogDefault",
    "FatenLog10Default",
    "FatenLog1pDefault",
    "FatenLog2Default",
    "FatenReciprocalDefault",
    "FatenNegDefault",
    "FatenRoundDefault",
    "FatenReluDefault",
    "FatenGeluDefault",
    "FatenRsqrtDefault",
    "FatenSigmoidDefault",
    "FatenSinDefault",
    "FatenSinhDefault",
    "FatenSqrtDefault",
    "FatenTanDefault",
    "FatenTanhDefault",
    "FatenTruncDefault",
    "FatenSignDefault",
    "FatenEluDefault",
    "FatenHardtanhDefault",
    "FatenLeakyReluDefault",
    "FatenIsinfDefault",
]


# Unary ====


class FatenAbsDefault(Faten):
    "`aten::abs(Tensor self) -> Tensor`"

    OP = ops.aten.abs.default

    self: torch.Tensor


class FatenAcosDefault(Faten):
    "`aten::acos(Tensor self) -> Tensor`"

    OP = ops.aten.acos.default

    self: torch.Tensor


class FatenAcoshDefault(Faten):
    "`aten::acosh(Tensor self) -> Tensor`"

    OP = ops.aten.acosh.default

    self: torch.Tensor


class FatenAsinhDefault(Faten):
    "`aten::asinh(Tensor self) -> Tensor`"

    OP = ops.aten.asinh.default

    self: torch.Tensor


class FatenAtanhDefault(Faten):
    "`aten::atanh(Tensor self) -> Tensor`"

    OP = ops.aten.atanh.default

    self: torch.Tensor


class FatenAsinDefault(Faten):
    "`aten::asin(Tensor self) -> Tensor`"

    OP = ops.aten.asin.default

    self: torch.Tensor


class FatenAtanDefault(Faten):
    "`aten::atan(Tensor self) -> Tensor`"

    OP = ops.aten.atan.default

    self: torch.Tensor


class FatenBitwiseNotDefault(Faten):
    "`aten::bitwise_not(Tensor self) -> Tensor`"

    OP = ops.aten.bitwise_not.default

    self: torch.Tensor


class FatenLogicalNotDefault(Faten):
    "`aten::logical_not(Tensor self) -> Tensor`"

    OP = ops.aten.logical_not.default

    self: torch.Tensor


class FatenCeilDefault(Faten):
    "`aten::ceil(Tensor self) -> Tensor`"

    OP = ops.aten.ceil.default

    self: torch.Tensor


class FatenClampDefault(Faten):
    "`aten::clamp(Tensor self, Scalar? min=None, Scalar? max=None) -> Tensor`"

    OP = ops.aten.clamp.default

    self: torch.Tensor
    min: Scalar | None = None
    max: Scalar | None = None


class FatenClampTensor(Faten):
    "`aten::clamp.Tensor(Tensor self, Tensor? min=None, Tensor? max=None) -> Tensor`"

    OP = ops.aten.clamp.Tensor

    self: torch.Tensor
    min: torch.Tensor | None = None
    max: torch.Tensor | None = None


class FatenCosDefault(Faten):
    "`aten::cos(Tensor self) -> Tensor`"

    OP = ops.aten.cos.default

    self: torch.Tensor


class FatenCoshDefault(Faten):
    "`aten::cosh(Tensor self) -> Tensor`"

    OP = ops.aten.cosh.default

    self: torch.Tensor


class FatenErfDefault(Faten):
    "`aten::erf(Tensor self) -> Tensor`"

    OP = ops.aten.erf.default

    self: torch.Tensor


class FatenExpDefault(Faten):
    "`aten::exp(Tensor self) -> Tensor`"

    OP = ops.aten.exp.default

    self: torch.Tensor


class FatenExpm1Default(Faten):
    "`aten::expm1(Tensor self) -> Tensor`"

    OP = ops.aten.expm1.default

    self: torch.Tensor


class FatenFloorDefault(Faten):
    "`aten::floor(Tensor self) -> Tensor`"

    OP = ops.aten.floor.default

    self: torch.Tensor


class FatenIsnanDefault(Faten):
    "`aten::isnan(Tensor self) -> Tensor`"

    OP = ops.aten.isnan.default

    self: torch.Tensor


class FatenLogDefault(Faten):
    "`aten::log(Tensor self) -> Tensor`"

    OP = ops.aten.log.default

    self: torch.Tensor


class FatenLog10Default(Faten):
    "`aten::log10(Tensor self) -> Tensor`"

    OP = ops.aten.log10.default

    self: torch.Tensor


class FatenLog1pDefault(Faten):
    "`aten::log1p(Tensor self) -> Tensor`"

    OP = ops.aten.log1p.default

    self: torch.Tensor


class FatenLog2Default(Faten):
    "`aten::log2(Tensor self) -> Tensor`"

    OP = ops.aten.log2.default

    self: torch.Tensor


class FatenReciprocalDefault(Faten):
    "`aten::reciprocal(Tensor self) -> Tensor`"

    OP = ops.aten.reciprocal.default

    self: torch.Tensor


class FatenNegDefault(Faten):
    "`aten::neg(Tensor self) -> Tensor`"

    OP = ops.aten.neg.default

    self: torch.Tensor


class FatenRoundDefault(Faten):
    "`aten::round(Tensor self) -> Tensor`"

    OP = ops.aten.round.default

    self: torch.Tensor


class FatenReluDefault(Faten):
    "`aten::relu(Tensor self) -> Tensor`"

    OP = ops.aten.relu.default

    self: torch.Tensor


class FatenGeluDefault(Faten):
    "`aten::gelu(Tensor self, *, str approximate='none') -> Tensor`"

    OP = ops.aten.gelu.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    approximate: str = "none"


class FatenRsqrtDefault(Faten):
    "`aten::rsqrt(Tensor self) -> Tensor`"

    OP = ops.aten.rsqrt.default

    self: torch.Tensor


class FatenSigmoidDefault(Faten):
    "`aten::sigmoid(Tensor self) -> Tensor`"

    OP = ops.aten.sigmoid.default

    self: torch.Tensor


class FatenSinDefault(Faten):
    "`aten::sin(Tensor self) -> Tensor`"

    OP = ops.aten.sin.default

    self: torch.Tensor


class FatenSinhDefault(Faten):
    "`aten::sinh(Tensor self) -> Tensor`"

    OP = ops.aten.sinh.default

    self: torch.Tensor


class FatenSqrtDefault(Faten):
    "`aten::sqrt(Tensor self) -> Tensor`"

    OP = ops.aten.sqrt.default

    self: torch.Tensor


class FatenTanDefault(Faten):
    "`aten::tan(Tensor self) -> Tensor`"

    OP = ops.aten.tan.default

    self: torch.Tensor


class FatenTanhDefault(Faten):
    "`aten::tanh(Tensor self) -> Tensor`"

    OP = ops.aten.tanh.default

    self: torch.Tensor


class FatenTruncDefault(Faten):
    "`aten::trunc(Tensor self) -> Tensor`"

    OP = ops.aten.trunc.default

    self: torch.Tensor


class FatenSignDefault(Faten):
    "`aten::sign(Tensor self) -> Tensor`"

    OP = ops.aten.sign.default

    self: torch.Tensor


class FatenEluDefault(Faten):
    "`aten::elu(Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1) -> Tensor`"

    OP = ops.aten.elu.default

    self: torch.Tensor
    alpha: Scalar = 1
    scale: Scalar = 1
    input_scale: Scalar = 1


class FatenHardtanhDefault(Faten):
    "`aten::hardtanh(Tensor self, Scalar min_val=-1, Scalar max_val=1) -> Tensor`"

    OP = ops.aten.hardtanh.default

    self: torch.Tensor
    min_val: Scalar = -1
    max_val: Scalar = 1


class FatenLeakyReluDefault(Faten):
    "`aten::leaky_relu(Tensor self, Scalar negative_slope=0.01) -> Tensor`"

    OP = ops.aten.leaky_relu.default

    self: torch.Tensor
    negative_slope: Scalar = 0.01


class FatenIsinfDefault(Faten):
    "`aten::isinf(Tensor self) -> Tensor`"

    OP = ops.aten.isinf.default

    self: torch.Tensor
