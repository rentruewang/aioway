# Copyright (c) AIoWay Authors - All Rights Reserved

"Remaining arithmetic, comparison and logical ops (the rest are in `binary.py`)."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["DivScalarMode", "DivTensorMode", "FmodScalar", "FmodTensor", "RemainderScalar", "RemainderTensor", "PowScalar", "PowTensorScalar", "PowTensorTensor", "Maximum", "Minimum", "Atan2", "Atan2Out", "BitwiseAndScalar", "BitwiseAndTensor", "BitwiseOrScalar", "BitwiseOrTensor", "BitwiseXorScalar", "BitwiseXorTensor", "BitwiseNot", "LogicalAnd", "LogicalOr", "LogicalXor", "LogicalNot", "WhereSelf", "Clamp", "ClampTensor"]


class _ArithBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _BinaryScalar(_ArithBase, abc.ABC):
    self: torch.Tensor
    other: Scalar


class _BinaryTensor(_ArithBase, abc.ABC):
    self: torch.Tensor
    other: torch.Tensor


class _Unary(_ArithBase, abc.ABC):
    self: torch.Tensor


class DivScalarMode(_ArithBase):
    KEY = ops.aten.div.Scalar_mode

    self: torch.Tensor
    other: Scalar
    _: dcls.KW_ONLY
    rounding_mode: str | None


class DivTensorMode(_ArithBase):
    KEY = ops.aten.div.Tensor_mode

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    rounding_mode: str | None


class FmodScalar(_BinaryScalar):
    KEY = ops.aten.fmod.Scalar


class FmodTensor(_BinaryTensor):
    KEY = ops.aten.fmod.Tensor


class RemainderScalar(_BinaryScalar):
    KEY = ops.aten.remainder.Scalar


class RemainderTensor(_BinaryTensor):
    KEY = ops.aten.remainder.Tensor


class PowScalar(_ArithBase):
    KEY = ops.aten.pow.Scalar

    self: Scalar
    exponent: torch.Tensor


class PowTensorScalar(_ArithBase):
    KEY = ops.aten.pow.Tensor_Scalar

    self: torch.Tensor
    exponent: Scalar


class PowTensorTensor(_ArithBase):
    KEY = ops.aten.pow.Tensor_Tensor

    self: torch.Tensor
    exponent: torch.Tensor


class Maximum(_BinaryTensor):
    KEY = ops.aten.maximum.default


class Minimum(_BinaryTensor):
    KEY = ops.aten.minimum.default


class Atan2(_BinaryTensor):
    KEY = ops.aten.atan2.default


class Atan2Out(_ArithBase):
    KEY = ops.aten.atan2.out

    self: torch.Tensor
    other: torch.Tensor
    _: dcls.KW_ONLY
    out: torch.Tensor


class BitwiseAndScalar(_BinaryScalar):
    KEY = ops.aten.bitwise_and.Scalar


class BitwiseAndTensor(_BinaryTensor):
    KEY = ops.aten.bitwise_and.Tensor


class BitwiseOrScalar(_BinaryScalar):
    KEY = ops.aten.bitwise_or.Scalar


class BitwiseOrTensor(_BinaryTensor):
    KEY = ops.aten.bitwise_or.Tensor


class BitwiseXorScalar(_BinaryScalar):
    KEY = ops.aten.bitwise_xor.Scalar


class BitwiseXorTensor(_BinaryTensor):
    KEY = ops.aten.bitwise_xor.Tensor


class BitwiseNot(_Unary):
    KEY = ops.aten.bitwise_not.default


class LogicalAnd(_BinaryTensor):
    KEY = ops.aten.logical_and.default


class LogicalOr(_BinaryTensor):
    KEY = ops.aten.logical_or.default


class LogicalXor(_BinaryTensor):
    KEY = ops.aten.logical_xor.default


class LogicalNot(_Unary):
    KEY = ops.aten.logical_not.default


class WhereSelf(_ArithBase):
    KEY = ops.aten.where.self

    condition: torch.Tensor
    self: torch.Tensor
    other: torch.Tensor


class Clamp(_ArithBase):
    KEY = ops.aten.clamp.default

    self: torch.Tensor
    min: Scalar | None = None
    max: Scalar | None = None


class ClampTensor(_ArithBase):
    KEY = ops.aten.clamp.Tensor

    self: torch.Tensor
    min: torch.Tensor | None = None
    max: torch.Tensor | None = None
