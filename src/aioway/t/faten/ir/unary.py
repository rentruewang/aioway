# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of elementwise unary core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import Unary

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


class FatenAbsDefault(Unary):
    """
    aten::abs(Tensor self) -> Tensor
    """

    OP = ops.aten.abs.default


class FatenAcosDefault(Unary):
    """
    aten::acos(Tensor self) -> Tensor
    """

    OP = ops.aten.acos.default


class FatenAcoshDefault(Unary):
    """
    aten::acosh(Tensor self) -> Tensor
    """

    OP = ops.aten.acosh.default


class FatenAsinhDefault(Unary):
    """
    aten::asinh(Tensor self) -> Tensor
    """

    OP = ops.aten.asinh.default


class FatenAtanhDefault(Unary):
    """
    aten::atanh(Tensor self) -> Tensor
    """

    OP = ops.aten.atanh.default


class FatenAsinDefault(Unary):
    """
    aten::asin(Tensor self) -> Tensor
    """

    OP = ops.aten.asin.default


class FatenAtanDefault(Unary):
    """
    aten::atan(Tensor self) -> Tensor
    """

    OP = ops.aten.atan.default


class FatenBitwiseNotDefault(Unary):
    """
    aten::bitwise_not(Tensor self) -> Tensor
    """

    OP = ops.aten.bitwise_not.default


class FatenLogicalNotDefault(Unary):
    """
    aten::logical_not(Tensor self) -> Tensor
    """

    OP = ops.aten.logical_not.default


class FatenCeilDefault(Unary):
    """
    aten::ceil(Tensor self) -> Tensor
    """

    OP = ops.aten.ceil.default


class FatenClampDefault(Faten):
    """
    aten::clamp(Tensor self, Scalar? min=None, Scalar? max=None) -> Tensor
    """

    OP = ops.aten.clamp.default

    self: torch.Tensor
    min: Scalar | None = None
    max: Scalar | None = None


class FatenClampTensor(Faten):
    """
    aten::clamp.Tensor(Tensor self, Tensor? min=None, Tensor? max=None) -> Tensor
    """

    OP = ops.aten.clamp.Tensor

    self: torch.Tensor
    min: torch.Tensor | None = None
    max: torch.Tensor | None = None


class FatenCosDefault(Unary):
    """
    aten::cos(Tensor self) -> Tensor
    """

    OP = ops.aten.cos.default


class FatenCoshDefault(Unary):
    """
    aten::cosh(Tensor self) -> Tensor
    """

    OP = ops.aten.cosh.default


class FatenErfDefault(Unary):
    """
    aten::erf(Tensor self) -> Tensor
    """

    OP = ops.aten.erf.default


class FatenExpDefault(Unary):
    """
    aten::exp(Tensor self) -> Tensor
    """

    OP = ops.aten.exp.default


class FatenExpm1Default(Unary):
    """
    aten::expm1(Tensor self) -> Tensor
    """

    OP = ops.aten.expm1.default


class FatenFloorDefault(Unary):
    """
    aten::floor(Tensor self) -> Tensor
    """

    OP = ops.aten.floor.default


class FatenIsnanDefault(Unary):
    """
    aten::isnan(Tensor self) -> Tensor
    """

    OP = ops.aten.isnan.default


class FatenLogDefault(Unary):
    """
    aten::log(Tensor self) -> Tensor
    """

    OP = ops.aten.log.default


class FatenLog10Default(Unary):
    """
    aten::log10(Tensor self) -> Tensor
    """

    OP = ops.aten.log10.default


class FatenLog1pDefault(Unary):
    """
    aten::log1p(Tensor self) -> Tensor
    """

    OP = ops.aten.log1p.default


class FatenLog2Default(Unary):
    """
    aten::log2(Tensor self) -> Tensor
    """

    OP = ops.aten.log2.default


class FatenReciprocalDefault(Unary):
    """
    aten::reciprocal(Tensor self) -> Tensor
    """

    OP = ops.aten.reciprocal.default


class FatenNegDefault(Unary):
    """
    aten::neg(Tensor self) -> Tensor
    """

    OP = ops.aten.neg.default


class FatenRoundDefault(Unary):
    """
    aten::round(Tensor self) -> Tensor
    """

    OP = ops.aten.round.default


class FatenReluDefault(Unary):
    """
    aten::relu(Tensor self) -> Tensor
    """

    OP = ops.aten.relu.default


class FatenGeluDefault(Faten):
    """
    aten::gelu(Tensor self, *, str approximate='none') -> Tensor
    """

    OP = ops.aten.gelu.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    approximate: str = "none"


class FatenRsqrtDefault(Unary):
    """
    aten::rsqrt(Tensor self) -> Tensor
    """

    OP = ops.aten.rsqrt.default


class FatenSigmoidDefault(Unary):
    """
    aten::sigmoid(Tensor self) -> Tensor
    """

    OP = ops.aten.sigmoid.default


class FatenSinDefault(Unary):
    """
    aten::sin(Tensor self) -> Tensor
    """

    OP = ops.aten.sin.default


class FatenSinhDefault(Unary):
    """
    aten::sinh(Tensor self) -> Tensor
    """

    OP = ops.aten.sinh.default


class FatenSqrtDefault(Unary):
    """
    aten::sqrt(Tensor self) -> Tensor
    """

    OP = ops.aten.sqrt.default


class FatenTanDefault(Unary):
    """
    aten::tan(Tensor self) -> Tensor
    """

    OP = ops.aten.tan.default


class FatenTanhDefault(Unary):
    """
    aten::tanh(Tensor self) -> Tensor
    """

    OP = ops.aten.tanh.default


class FatenTruncDefault(Unary):
    """
    aten::trunc(Tensor self) -> Tensor
    """

    OP = ops.aten.trunc.default


class FatenSignDefault(Unary):
    """
    aten::sign(Tensor self) -> Tensor
    """

    OP = ops.aten.sign.default


class FatenEluDefault(Faten):
    """
    aten::elu(
        Tensor self, Scalar alpha=1, Scalar scale=1, Scalar input_scale=1
    ) -> Tensor
    """

    OP = ops.aten.elu.default

    self: torch.Tensor
    alpha: Scalar = 1
    scale: Scalar = 1
    input_scale: Scalar = 1


class FatenHardtanhDefault(Faten):
    """
    aten::hardtanh(Tensor self, Scalar min_val=-1, Scalar max_val=1) -> Tensor
    """

    OP = ops.aten.hardtanh.default

    self: torch.Tensor
    min_val: Scalar = -1
    max_val: Scalar = 1


class FatenLeakyReluDefault(Faten):
    """
    aten::leaky_relu(Tensor self, Scalar negative_slope=0.01) -> Tensor
    """

    OP = ops.aten.leaky_relu.default

    self: torch.Tensor
    negative_slope: Scalar = 0.01


class FatenIsinfDefault(Unary):
    """
    aten::isinf(Tensor self) -> Tensor
    """

    OP = ops.aten.isinf.default
