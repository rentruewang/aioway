# Copyright (c) AIoWay Authors - All Rights Reserved

"Reduction, scan and sort ops."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["SumDimIntList", "Mean", "MeanDim", "Prod", "ProdDimInt", "VarCorrection", "VarDim", "Amax", "Amin", "MaxDim", "MinDim", "Argmax", "Argmin", "Any", "AnyDim", "AnyDims", "Cumsum", "Sort", "Topk"]


class _ReductionsBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _ReduceDimsDtype(_ReductionsBase, abc.ABC):
    self: torch.Tensor
    dim: list[int] | None
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class _ReduceAll(_ReductionsBase, abc.ABC):
    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class _ReduceDims(_ReductionsBase, abc.ABC):
    self: torch.Tensor
    dim: list[int] = dcls.field(default_factory=list)
    keepdim: bool = False


class _ReduceDim(_ReductionsBase, abc.ABC):
    self: torch.Tensor
    dim: int
    keepdim: bool = False


class _ReduceOptionalDim(_ReductionsBase, abc.ABC):
    self: torch.Tensor
    dim: int | None = None
    keepdim: bool = False


class SumDimIntList(_ReduceDimsDtype):
    KEY = ops.aten.sum.dim_IntList


class Mean(_ReduceAll):
    KEY = ops.aten.mean.default


class MeanDim(_ReduceDimsDtype):
    KEY = ops.aten.mean.dim


class Prod(_ReduceAll):
    KEY = ops.aten.prod.default


class ProdDimInt(_ReductionsBase):
    KEY = ops.aten.prod.dim_int

    self: torch.Tensor
    dim: int
    keepdim: bool = False
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class VarCorrection(_ReductionsBase):
    KEY = ops.aten.var.correction

    self: torch.Tensor
    dim: list[int] | None = None
    _: dcls.KW_ONLY
    correction: Scalar | None = None
    keepdim: bool = False


class VarDim(_ReductionsBase):
    KEY = ops.aten.var.dim

    self: torch.Tensor
    dim: list[int] | None
    unbiased: bool = True
    keepdim: bool = False


class Amax(_ReduceDims):
    KEY = ops.aten.amax.default


class Amin(_ReduceDims):
    KEY = ops.aten.amin.default


class MaxDim(_ReduceDim):
    KEY = ops.aten.max.dim


class MinDim(_ReduceDim):
    KEY = ops.aten.min.dim


class Argmax(_ReduceOptionalDim):
    KEY = ops.aten.argmax.default


class Argmin(_ReduceOptionalDim):
    KEY = ops.aten.argmin.default


class Any(_ReductionsBase):
    KEY = ops.aten.any.default

    self: torch.Tensor


class AnyDim(_ReduceDim):
    KEY = ops.aten.any.dim


class AnyDims(_ReductionsBase):
    KEY = ops.aten.any.dims

    self: torch.Tensor
    dim: list[int] | None = None
    keepdim: bool = False


class Cumsum(_ReductionsBase):
    KEY = ops.aten.cumsum.default

    self: torch.Tensor
    dim: int
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None


class Sort(_ReductionsBase):
    KEY = ops.aten.sort.default

    self: torch.Tensor
    dim: int = -1
    descending: bool = False


class Topk(_ReductionsBase):
    KEY = ops.aten.topk.default

    self: torch.Tensor
    k: int
    dim: int = -1
    largest: bool = True
    sorted: bool = True
