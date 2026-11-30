# Copyright (c) AIoWay Authors - All Rights Reserved

"View and shape ops."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten

__all__ = ["View", "Alias", "AsStrided", "Expand", "Permute", "SqueezeDim", "SqueezeDims", "Unsqueeze", "SelectInt", "SliceTensor", "Diagonal", "SplitWithSizes", "Cat", "Repeat", "Flip"]


class _ViewsBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _SelfDims(_ViewsBase, abc.ABC):
    self: torch.Tensor
    dims: list[int]


class _SelfDim(_ViewsBase, abc.ABC):
    self: torch.Tensor
    dim: int


class View(_ViewsBase):
    KEY = ops.aten.view.default

    self: torch.Tensor
    size: list[int]


class Alias(_ViewsBase):
    KEY = ops.aten.alias.default

    self: torch.Tensor


class AsStrided(_ViewsBase):
    KEY = ops.aten.as_strided.default

    self: torch.Tensor
    size: list[int]
    stride: list[int]
    storage_offset: int | None = None


class Expand(_ViewsBase):
    KEY = ops.aten.expand.default

    self: torch.Tensor
    size: list[int]
    _: dcls.KW_ONLY
    implicit: bool = False


class Permute(_SelfDims):
    KEY = ops.aten.permute.default


class SqueezeDim(_SelfDim):
    KEY = ops.aten.squeeze.dim


class SqueezeDims(_ViewsBase):
    KEY = ops.aten.squeeze.dims

    self: torch.Tensor
    dim: list[int]


class Unsqueeze(_SelfDim):
    KEY = ops.aten.unsqueeze.default


class SelectInt(_ViewsBase):
    KEY = ops.aten.select.int

    self: torch.Tensor
    dim: int
    index: int


class SliceTensor(_ViewsBase):
    KEY = ops.aten.slice.Tensor

    self: torch.Tensor
    dim: int = 0
    start: int | None = None
    end: int | None = None
    step: int = 1


class Diagonal(_ViewsBase):
    KEY = ops.aten.diagonal.default

    self: torch.Tensor
    offset: int = 0
    dim1: int = 0
    dim2: int = 1


class SplitWithSizes(_ViewsBase):
    KEY = ops.aten.split_with_sizes.default

    self: torch.Tensor
    split_sizes: list[int]
    dim: int = 0


class Cat(_ViewsBase):
    KEY = ops.aten.cat.default

    tensors: list[torch.Tensor]
    dim: int = 0


class Repeat(_ViewsBase):
    KEY = ops.aten.repeat.default

    self: torch.Tensor
    repeats: list[int]


class Flip(_SelfDims):
    KEY = ops.aten.flip.default
