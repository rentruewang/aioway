# Copyright (c) AIoWay Authors - All Rights Reserved

"Shared bases of the IR `Faten` classes, one per signature shared by several aten ops."

import dataclasses as dcls

import torch

from aioway.t.faten.faten import Faten, Scalar

__all__ = [
    "Unary",
    "Binary",
    "BinaryTensor",
    "BinaryScalar",
    "BinaryAlpha",
    "Matmul",
    "Dim",
    "Dims",
    "DimReduce",
    "ArgReduce",
    "ExtremumReduce",
    "DtypeReduce",
    "DimsDtypeReduce",
    "Pad",
    "AdaptivePool",
    "Scatter",
    "Softmax",
    "Random",
]


class Unary(Faten):
    self: torch.Tensor


class Binary(Faten):
    self: torch.Tensor | Scalar
    other: torch.Tensor | Scalar


class BinaryTensor(Faten):
    self: torch.Tensor
    other: torch.Tensor


class BinaryScalar(Faten):
    self: torch.Tensor
    other: Scalar


class BinaryAlpha(Binary):
    "`add` and `sub` have `alpha`, the other binary ops do not."

    alpha: Scalar = 1


class Matmul(Faten):
    self: torch.Tensor
    mat2: torch.Tensor


class Dim(Faten):
    self: torch.Tensor
    dim: int


class Dims(Faten):
    self: torch.Tensor
    dims: list[int]


class DimReduce(Faten):
    self: torch.Tensor
    dim: int
    keepdim: bool = False


class ArgReduce(Faten):
    self: torch.Tensor
    dim: int | None = None
    keepdim: bool = False


class ExtremumReduce(Faten):
    self: torch.Tensor
    dim: list[int] = dcls.field(default_factory=list)
    keepdim: bool = False


class DtypeReduce(Faten):
    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class DimsDtypeReduce(Faten):
    self: torch.Tensor
    dim: list[int] | None
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class Pad(Faten):
    self: torch.Tensor
    padding: list[int]


class AdaptivePool(Faten):
    self: torch.Tensor
    output_size: list[int]


class Scatter(Faten):
    self: torch.Tensor
    dim: int
    index: torch.Tensor
    src: torch.Tensor


class Softmax(Faten):
    self: torch.Tensor
    dim: int
    half_to_float: bool


class Random(Faten):
    size: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
