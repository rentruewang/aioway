# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of creation, random and sort core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import Random

__all__ = [
    "FatenArangeStartStep",
    "FatenEmptyMemoryFormat",
    "FatenEmptyStridedDefault",
    "FatenFillScalar",
    "FatenFullDefault",
    "FatenFullLikeDefault",
    "FatenScalarTensorDefault",
    "FatenNativeDropoutDefault",
    "FatenRandDefault",
    "FatenRandnDefault",
    "FatenRandpermDefault",
    "FatenSortDefault",
    "FatenTopkDefault",
]


# Creation ====


class FatenArangeStartStep(Faten):
    """
    aten::arange.start_step(
        Scalar start,
        Scalar end,
        Scalar step=1,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.arange.start_step

    start: Scalar
    end: Scalar
    step: Scalar = 1
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class FatenEmptyMemoryFormat(Faten):
    """
    aten::empty.memory_format(
        SymInt[] size,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
        MemoryFormat? memory_format=None,
    ) -> Tensor
    """

    OP = ops.aten.empty.memory_format

    size: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    memory_format: torch.memory_format | None = None


class FatenEmptyStridedDefault(Faten):
    """
    aten::empty_strided(
        SymInt[] size,
        SymInt[] stride,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.empty_strided.default

    size: list[int]
    stride: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class FatenFillScalar(Faten):
    """
    aten::fill.Scalar(Tensor self, Scalar value) -> Tensor
    """

    OP = ops.aten.fill.Scalar

    self: torch.Tensor
    value: Scalar


class FatenFullDefault(Faten):
    """
    aten::full(
        SymInt[] size,
        Scalar fill_value,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.full.default

    size: list[int]
    fill_value: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class FatenFullLikeDefault(Faten):
    """
    aten::full_like(
        Tensor self,
        Scalar fill_value,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
        MemoryFormat? memory_format=None,
    ) -> Tensor
    """

    OP = ops.aten.full_like.default

    self: torch.Tensor
    fill_value: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    memory_format: torch.memory_format | None = None


class FatenScalarTensorDefault(Faten):
    """
    aten::scalar_tensor(
        Scalar s,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.scalar_tensor.default

    s: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


# Random ====


class FatenNativeDropoutDefault(Faten):
    """
    aten::native_dropout(Tensor input, float p, bool? train) -> (Tensor, Tensor)
    """

    OP = ops.aten.native_dropout.default

    input: torch.Tensor
    p: float
    train: bool | None


class FatenRandDefault(Random):
    """
    aten::rand(
        SymInt[] size,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.rand.default


class FatenRandnDefault(Random):
    """
    aten::randn(
        SymInt[] size,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.randn.default


class FatenRandpermDefault(Faten):
    """
    aten::randperm(
        SymInt n,
        *,
        ScalarType? dtype=long,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
    ) -> Tensor
    """

    OP = ops.aten.randperm.default

    n: int
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = torch.long
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


# Sort ====


class FatenSortDefault(Faten):
    """
    aten::sort(
        Tensor self, int dim=-1, bool descending=False
    ) -> (Tensor values, Tensor indices)
    """

    OP = ops.aten.sort.default

    self: torch.Tensor
    dim: int = -1
    descending: bool = False


class FatenTopkDefault(Faten):
    """
    aten::topk(
        Tensor self, SymInt k, int dim=-1, bool largest=True, bool sorted=True
    ) -> (Tensor values, Tensor indices)
    """

    OP = ops.aten.topk.default

    self: torch.Tensor
    k: int
    dim: int = -1
    largest: bool = True
    sorted: bool = True
