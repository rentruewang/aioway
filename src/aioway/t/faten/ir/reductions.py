# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of reduction core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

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


class FatenAnyDim(Faten):
    "`aten::any.dim(Tensor self, int dim, bool keepdim=False) -> Tensor`"

    OP = ops.aten.any.dim

    self: torch.Tensor
    dim: int
    keepdim: bool = False


class FatenAnyDims(Faten):
    "`aten::any.dims(Tensor self, int[]? dim=None, bool keepdim=False) -> Tensor`"

    OP = ops.aten.any.dims

    self: torch.Tensor
    dim: list[int] | None = None
    keepdim: bool = False


class FatenArgmaxDefault(Faten):
    "`aten::argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor`"

    OP = ops.aten.argmax.default

    self: torch.Tensor
    dim: int | None = None
    keepdim: bool = False


class FatenArgminDefault(Faten):
    "`aten::argmin(Tensor self, int? dim=None, bool keepdim=False) -> Tensor`"

    OP = ops.aten.argmin.default

    self: torch.Tensor
    dim: int | None = None
    keepdim: bool = False


class FatenCumsumDefault(Faten):
    "`aten::cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.cumsum.default

    self: torch.Tensor
    dim: int
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenMaxDim(Faten):
    "`aten::max.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)`"

    OP = ops.aten.max.dim

    self: torch.Tensor
    dim: int
    keepdim: bool = False


class FatenAmaxDefault(Faten):
    "`aten::amax(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor`"

    OP = ops.aten.amax.default

    self: torch.Tensor
    dim: list[int] = dcls.field(default_factory=list)
    keepdim: bool = False


class FatenMeanDefault(Faten):
    "`aten::mean(Tensor self, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.mean.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenMeanDim(Faten):
    "`aten::mean.dim(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.mean.dim

    self: torch.Tensor
    dim: list[int] | None
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenMinDim(Faten):
    "`aten::min.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)`"

    OP = ops.aten.min.dim

    self: torch.Tensor
    dim: int
    keepdim: bool = False


class FatenAminDefault(Faten):
    "`aten::amin(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor`"

    OP = ops.aten.amin.default

    self: torch.Tensor
    dim: list[int] = dcls.field(default_factory=list)
    keepdim: bool = False


class FatenSumDimIntList(Faten):
    "`aten::sum.dim_IntList(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.sum.dim_IntList

    self: torch.Tensor
    dim: list[int] | None
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenProdDefault(Faten):
    "`aten::prod(Tensor self, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.prod.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenProdDimInt(Faten):
    "`aten::prod.dim_int(Tensor self, int dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor`"

    OP = ops.aten.prod.dim_int

    self: torch.Tensor
    dim: int
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class FatenVarDim(Faten):
    "`aten::var.dim(Tensor self, int[1]? dim, bool unbiased=True, bool keepdim=False) -> Tensor`"

    OP = ops.aten.var.dim

    self: torch.Tensor
    dim: list[int] | None
    unbiased: bool = True
    keepdim: bool = False


class FatenVarCorrection(Faten):
    "`aten::var.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> Tensor`"

    OP = ops.aten.var.correction

    self: torch.Tensor
    dim: list[int] | None = None
    _: dcls.KW_ONLY
    correction: Scalar | None = None
    keepdim: bool = False


class FatenAnyDefault(Faten):
    "`aten::any(Tensor self) -> Tensor`"

    OP = ops.aten.any.default

    self: torch.Tensor
