# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of reduction core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import (
    ArgReduce,
    DimReduce,
    DimsDtypeReduce,
    DtypeReduce,
    ExtremumReduce,
    Unary,
)

__all__ = [
    "FatenAnyDim",
    "FatenAnyDims",
    "FatenArgmaxDefault",
    "FatenArgminDefault",
    "FatenCumsumDefault",
    "FatenMaxDim",
    "FatenAmaxDefault",
    "FatenMeanDefault",
    "FatenMeanDim",
    "FatenMinDim",
    "FatenAminDefault",
    "FatenSumDimIntList",
    "FatenProdDefault",
    "FatenProdDimInt",
    "FatenVarDim",
    "FatenVarCorrection",
    "FatenAnyDefault",
]


# Reductions ====


class FatenAnyDim(DimReduce):
    """
    aten::any.dim(Tensor self, int dim, bool keepdim=False) -> Tensor
    """

    OP = ops.aten.any.dim


class FatenAnyDims(Faten):
    """
    aten::any.dims(Tensor self, int[]? dim=None, bool keepdim=False) -> Tensor
    """

    OP = ops.aten.any.dims

    self: torch.Tensor
    dim: list[int] | None = None
    keepdim: bool = False


class FatenArgmaxDefault(ArgReduce):
    """
    aten::argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor
    """

    OP = ops.aten.argmax.default


class FatenArgminDefault(ArgReduce):
    """
    aten::argmin(Tensor self, int? dim=None, bool keepdim=False) -> Tensor
    """

    OP = ops.aten.argmin.default


class FatenCumsumDefault(Faten):
    """
    aten::cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor
    """

    OP = ops.aten.cumsum.default

    self: torch.Tensor
    dim: int
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenMaxDim(DimReduce):
    """
    aten::max.dim(
        Tensor self, int dim, bool keepdim=False
    ) -> (Tensor values, Tensor indices)
    """

    OP = ops.aten.max.dim


class FatenAmaxDefault(ExtremumReduce):
    """
    aten::amax(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor
    """

    OP = ops.aten.amax.default


class FatenMeanDefault(DtypeReduce):
    """
    aten::mean(Tensor self, *, ScalarType? dtype=None) -> Tensor
    """

    OP = ops.aten.mean.default


class FatenMeanDim(DimsDtypeReduce):
    """
    aten::mean.dim(
        Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None
    ) -> Tensor
    """

    OP = ops.aten.mean.dim


class FatenMinDim(DimReduce):
    """
    aten::min.dim(
        Tensor self, int dim, bool keepdim=False
    ) -> (Tensor values, Tensor indices)
    """

    OP = ops.aten.min.dim


class FatenAminDefault(ExtremumReduce):
    """
    aten::amin(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor
    """

    OP = ops.aten.amin.default


class FatenSumDimIntList(DimsDtypeReduce):
    """
    aten::sum.dim_IntList(
        Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None
    ) -> Tensor
    """

    OP = ops.aten.sum.dim_IntList


class FatenProdDefault(DtypeReduce):
    """
    aten::prod(Tensor self, *, ScalarType? dtype=None) -> Tensor
    """

    OP = ops.aten.prod.default


class FatenProdDimInt(Faten):
    """
    aten::prod.dim_int(
        Tensor self, int dim, bool keepdim=False, *, ScalarType? dtype=None
    ) -> Tensor
    """

    OP = ops.aten.prod.dim_int

    self: torch.Tensor
    dim: int
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenVarDim(Faten):
    """
    aten::var.dim(
        Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False
    ) -> Tensor
    """

    OP = ops.aten.var.dim

    self: torch.Tensor
    dim: list[int] | None
    unbiased: bool = True
    keepdim: bool = False


class FatenVarCorrection(Faten):
    """
    aten::var.correction(
        Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False
    ) -> Tensor
    """

    OP = ops.aten.var.correction

    self: torch.Tensor
    dim: list[int] | None = None
    _: dcls.KW_ONLY
    correction: Scalar | None = None
    keepdim: bool = False


class FatenAnyDefault(Unary):
    """
    aten::any(Tensor self) -> Tensor
    """

    OP = ops.aten.any.default
