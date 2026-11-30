# Copyright (c) AIoWay Authors - All Rights Reserved

"Unary elementwise ops."

import abc
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten

__all__ = ["Abs", "Neg", "Sign", "Reciprocal", "Sqrt", "Rsqrt", "Exp", "Expm1", "Log", "Log10", "Log1p", "Log2", "Erf", "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Tanh", "Asinh", "Acosh", "Atanh", "Ceil", "Floor", "Round", "Trunc", "Isinf", "Isnan"]


class _UnaryBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _Unary(_UnaryBase, abc.ABC):
    self: torch.Tensor


class Abs(_Unary):
    KEY = ops.aten.abs.default


class Neg(_Unary):
    KEY = ops.aten.neg.default


class Sign(_Unary):
    KEY = ops.aten.sign.default


class Reciprocal(_Unary):
    KEY = ops.aten.reciprocal.default


class Sqrt(_Unary):
    KEY = ops.aten.sqrt.default


class Rsqrt(_Unary):
    KEY = ops.aten.rsqrt.default


class Exp(_Unary):
    KEY = ops.aten.exp.default


class Expm1(_Unary):
    KEY = ops.aten.expm1.default


class Log(_Unary):
    KEY = ops.aten.log.default


class Log10(_Unary):
    KEY = ops.aten.log10.default


class Log1p(_Unary):
    KEY = ops.aten.log1p.default


class Log2(_Unary):
    KEY = ops.aten.log2.default


class Erf(_Unary):
    KEY = ops.aten.erf.default


class Sin(_Unary):
    KEY = ops.aten.sin.default


class Cos(_Unary):
    KEY = ops.aten.cos.default


class Tan(_Unary):
    KEY = ops.aten.tan.default


class Asin(_Unary):
    KEY = ops.aten.asin.default


class Acos(_Unary):
    KEY = ops.aten.acos.default


class Atan(_Unary):
    KEY = ops.aten.atan.default


class Sinh(_Unary):
    KEY = ops.aten.sinh.default


class Cosh(_Unary):
    KEY = ops.aten.cosh.default


class Tanh(_Unary):
    KEY = ops.aten.tanh.default


class Asinh(_Unary):
    KEY = ops.aten.asinh.default


class Acosh(_Unary):
    KEY = ops.aten.acosh.default


class Atanh(_Unary):
    KEY = ops.aten.atanh.default


class Ceil(_Unary):
    KEY = ops.aten.ceil.default


class Floor(_Unary):
    KEY = ops.aten.floor.default


class Round(_Unary):
    KEY = ops.aten.round.default


class Trunc(_Unary):
    KEY = ops.aten.trunc.default


class Isinf(_Unary):
    KEY = ops.aten.isinf.default


class Isnan(_Unary):
    KEY = ops.aten.isnan.default
