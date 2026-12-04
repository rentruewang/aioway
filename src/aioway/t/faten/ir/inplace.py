# Copyright (c) AIoWay Authors - All Rights Reserved

"Non-core in-place ops that survive decomposition (core has no mutation), for `FATEN_FLOPS`."

import dataclasses as dcls
import typing

import torch
from torch import _ops, ops

from aioway.t.faten.faten import Faten

from ._bases import Binary, BinaryAlpha

__all__ = [
    "FatenAdd_Tensor",
    "FatenMul_Tensor",
    "FatenDiv_Scalar",
    "FatenCopy_Default",
    "FatenUniform_Default",
    "FatenNormal_Default",
    "FatenBernoulli_Float",
]


# Binary ====


class FatenAdd_Tensor(BinaryAlpha):
    """
    aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
    """

    OP = ops.aten.add_.Tensor


class FatenMul_Tensor(Binary):
    """
    aten::mul_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)
    """

    OP = ops.aten.mul_.Tensor


class FatenDiv_Scalar(Binary):
    """
    aten::div_.Scalar(Tensor(a!) self, Scalar other) -> Tensor(a!)
    """

    OP = ops.aten.div_.Scalar


# Copy ====


class FatenCopy_Default(Faten):
    """
    aten::copy_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)
    """

    OP = ops.aten.copy_.default

    self: torch.Tensor
    src: torch.Tensor
    non_blocking: bool = False


# Random ====


class FatenUniform_Default(Faten):
    """
    aten::uniform_(Tensor(a!) self, float from=0., float to=1., *, Generator? generator=None) -> Tensor(a!)

    `from` is a keyword in Python, hence `from_`.
    """

    OP = ops.aten.uniform_.default

    self: torch.Tensor
    from_: float = 0.0
    to: float = 1.0
    _: dcls.KW_ONLY
    generator: torch.Generator | None = None

    @typing.override
    def unpack(self) -> tuple[_ops.OpOverload, tuple, dict]:
        op, args, kwargs = super().unpack()
        kwargs["from"] = kwargs.pop("from_")
        return op, args, kwargs


class FatenNormal_Default(Faten):
    """
    aten::normal_(Tensor(a!) self, float mean=0., float std=1., *, Generator? generator=None) -> Tensor(a!)
    """

    OP = ops.aten.normal_.default

    self: torch.Tensor
    mean: float = 0.0
    std: float = 1.0
    _: dcls.KW_ONLY
    generator: torch.Generator | None = None


class FatenBernoulli_Float(Faten):
    """
    aten::bernoulli_.float(Tensor(a!) self, float p=0.5, *, Generator? generator=None) -> Tensor(a!)
    """

    OP = ops.aten.bernoulli_.float

    self: torch.Tensor
    p: float = 0.5
    _: dcls.KW_ONLY
    generator: torch.Generator | None = None
