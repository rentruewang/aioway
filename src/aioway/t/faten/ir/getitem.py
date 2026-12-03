# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import Scatter, Unary

__all__ = [
    "FatenIndexTensor",
    "FatenIndexPutDefault",
    "FatenMaskedScatterDefault",
    "FatenIndexSelectDefault",
    "FatenNonzeroDefault",
    "FatenGatherDefault",
    "FatenSliceScatterDefault",
    "FatenSelectScatterDefault",
    "FatenScatterSrc",
    "FatenScatterValue",
    "FatenScatterAddDefault",
    "FatenScatterReduceTwo",
]


# Indexing ====


class FatenIndexTensor(Faten):
    """
    `Tensor[indices]`

    aten::index.Tensor(Tensor self, Tensor?[] indices) -> Tensor
    """

    OP = ops.aten.index.Tensor

    self: torch.Tensor
    indices: list[torch.Tensor | None]


class FatenIndexPutDefault(Faten):
    """
    aten::index_put(
        Tensor self, Tensor?[] indices, Tensor values, bool accumulate=False
    ) -> Tensor
    """

    OP = ops.aten.index_put.default

    self: torch.Tensor
    indices: list[torch.Tensor | None]
    values: torch.Tensor
    accumulate: bool = False


class FatenMaskedScatterDefault(Faten):
    """
    aten::masked_scatter(Tensor self, Tensor mask, Tensor source) -> Tensor
    """

    OP = ops.aten.masked_scatter.default

    self: torch.Tensor
    mask: torch.Tensor
    source: torch.Tensor


class FatenIndexSelectDefault(Faten):
    """
    aten::index_select(Tensor self, int dim, Tensor index) -> Tensor
    """

    OP = ops.aten.index_select.default

    self: torch.Tensor
    dim: int
    index: torch.Tensor


class FatenNonzeroDefault(Unary):
    """
    aten::nonzero(Tensor self) -> Tensor
    """

    OP = ops.aten.nonzero.default


class FatenGatherDefault(Faten):
    """
    aten::gather(
        Tensor self, int dim, Tensor index, *, bool sparse_grad=False
    ) -> Tensor
    """

    OP = ops.aten.gather.default

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    _: dcls.KW_ONLY
    sparse_grad: bool = False


# Scatter ====


class FatenSliceScatterDefault(Faten):
    """
    aten::slice_scatter(
        Tensor self,
        Tensor src,
        int dim=0,
        SymInt? start=None,
        SymInt? end=None,
        SymInt step=1,
    ) -> Tensor
    """

    OP = ops.aten.slice_scatter.default

    self: torch.Tensor
    src: torch.Tensor
    dim: int = 0
    start: int | None = None
    end: int | None = None
    step: int = 1


class FatenSelectScatterDefault(Faten):
    """
    aten::select_scatter(Tensor self, Tensor src, int dim, SymInt index) -> Tensor
    """

    OP = ops.aten.select_scatter.default

    self: torch.Tensor
    src: torch.Tensor
    dim: int
    index: int


class FatenScatterSrc(Scatter):
    """
    aten::scatter.src(Tensor self, int dim, Tensor index, Tensor src) -> Tensor
    """

    OP = ops.aten.scatter.src


class FatenScatterValue(Faten):
    """
    aten::scatter.value(Tensor self, int dim, Tensor index, Scalar value) -> Tensor
    """

    OP = ops.aten.scatter.value

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    value: Scalar


class FatenScatterAddDefault(Scatter):
    """
    aten::scatter_add(Tensor self, int dim, Tensor index, Tensor src) -> Tensor
    """

    OP = ops.aten.scatter_add.default


class FatenScatterReduceTwo(Faten):
    """
    aten::scatter_reduce.two(
        Tensor self,
        int dim,
        Tensor index,
        Tensor src,
        str reduce,
        *,
        bool include_self=True,
    ) -> Tensor
    """

    OP = ops.aten.scatter_reduce.two

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    src: torch.Tensor
    reduce: str
    _: dcls.KW_ONLY
    include_self: bool = True
