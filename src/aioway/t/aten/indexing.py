# Copyright (c) AIoWay Authors - All Rights Reserved

"Indexing and scatter ops (`index.Tensor` is in `getitem.py`)."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar
lazy from aioway.t import is_fake_tensor

__all__ = ["IndexPut", "IndexSelect", "Gather", "ScatterSrc", "ScatterValue", "ScatterAdd", "ScatterReduceTwo", "SelectScatter", "SliceScatter", "MaskedScatter", "Nonzero"]


class _IndexingBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _SelfDimIndexSrc(_IndexingBase, abc.ABC):
    self: torch.Tensor
    dim: int
    index: torch.Tensor
    src: torch.Tensor


class IndexPut(_IndexingBase):
    KEY = ops.aten.index_put.default

    self: torch.Tensor
    indices: list[torch.Tensor | None]
    values: torch.Tensor
    accumulate: bool = False


class IndexSelect(_IndexingBase):
    KEY = ops.aten.index_select.default

    self: torch.Tensor
    dim: int
    index: torch.Tensor


class Gather(_IndexingBase):
    KEY = ops.aten.gather.default

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    _: dcls.KW_ONLY
    sparse_grad: bool = False


class ScatterSrc(_SelfDimIndexSrc):
    KEY = ops.aten.scatter.src


class ScatterValue(_IndexingBase):
    KEY = ops.aten.scatter.value

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    value: Scalar


class ScatterAdd(_SelfDimIndexSrc):
    KEY = ops.aten.scatter_add.default


class ScatterReduceTwo(_IndexingBase):
    KEY = ops.aten.scatter_reduce.two

    self: torch.Tensor
    dim: int
    index: torch.Tensor
    src: torch.Tensor
    reduce: str
    _: dcls.KW_ONLY
    include_self: bool = True


class SelectScatter(_IndexingBase):
    KEY = ops.aten.select_scatter.default

    self: torch.Tensor
    src: torch.Tensor
    dim: int
    index: int


class SliceScatter(_IndexingBase):
    KEY = ops.aten.slice_scatter.default

    self: torch.Tensor
    src: torch.Tensor
    dim: int = 0
    start: int | None = None
    end: int | None = None
    step: int = 1


class MaskedScatter(_IndexingBase):
    KEY = ops.aten.masked_scatter.default

    self: torch.Tensor
    mask: torch.Tensor
    source: torch.Tensor


class Nonzero(_IndexingBase):
    "`nonzero` is data dependent, use the worst case (every element is nonzero) in fake mode."

    KEY = ops.aten.nonzero.default

    self: torch.Tensor

    @typing.override
    def ok(self) -> bool:
        return is_fake_tensor(self.self)

    @typing.override
    def forward(self) -> torch.Tensor:
        shape = (self.self.numel(), self.self.ndim)
        return torch.empty(shape, dtype=torch.int64, device=self.self.device)
