# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of view / shape core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten, Scalar

from ._bases import Dim, Dims, Unary

__all__ = [
    "FatenAsStridedDefault",
    "FatenCatDefault",
    "FatenConstantPadNdDefault",
    "FatenCopyDefault",
    "FatenDiagonalDefault",
    "FatenExpandDefault",
    "FatenPermuteDefault",
    "FatenRepeatDefault",
    "FatenSelectInt",
    "FatenSliceTensor",
    "FatenSplitWithSizesDefault",
    "FatenSqueezeDim",
    "FatenSqueezeDims",
    "FatenFlipDefault",
    "FatenUnsqueezeDefault",
    "FatenCloneDefault",
    "FatenToCopyDefault",
    "FatenViewDefault",
    "FatenAliasDefault",
]


# Views and shape ====


class FatenAsStridedDefault(Faten):
    """
    aten::as_strided(
        Tensor(a) self, SymInt[] size, SymInt[] stride, SymInt? storage_offset=None
    ) -> Tensor(a)
    """

    OP = ops.aten.as_strided.default

    self: torch.Tensor
    size: list[int]
    stride: list[int]
    storage_offset: int | None = None


class FatenCatDefault(Faten):
    """
    aten::cat(Tensor[] tensors, int dim=0) -> Tensor
    """

    OP = ops.aten.cat.default

    tensors: list[torch.Tensor]
    dim: int = 0


class FatenConstantPadNdDefault(Faten):
    """
    aten::constant_pad_nd(Tensor self, SymInt[] pad, Scalar value=0) -> Tensor
    """

    OP = ops.aten.constant_pad_nd.default

    self: torch.Tensor
    pad: list[int]
    value: Scalar = 0


class FatenCopyDefault(Faten):
    """
    aten::copy(Tensor self, Tensor src, bool non_blocking=False) -> Tensor
    """

    OP = ops.aten.copy.default

    self: torch.Tensor
    src: torch.Tensor
    non_blocking: bool = False


class FatenDiagonalDefault(Faten):
    """
    aten::diagonal(Tensor(a) self, int offset=0, int dim1=0, int dim2=1) -> Tensor(a)
    """

    OP = ops.aten.diagonal.default

    self: torch.Tensor
    offset: int = 0
    dim1: int = 0
    dim2: int = 1


class FatenExpandDefault(Faten):
    """
    aten::expand(Tensor(a) self, SymInt[] size, *, bool implicit=False) -> Tensor(a)
    """

    OP = ops.aten.expand.default

    self: torch.Tensor
    size: list[int]
    _: dcls.KW_ONLY
    implicit: bool = False


class FatenPermuteDefault(Dims):
    """
    aten::permute(Tensor(a) self, int[] dims) -> Tensor(a)
    """

    OP = ops.aten.permute.default


class FatenRepeatDefault(Faten):
    """
    aten::repeat(Tensor self, SymInt[] repeats) -> Tensor
    """

    OP = ops.aten.repeat.default

    self: torch.Tensor
    repeats: list[int]


class FatenSelectInt(Faten):
    """
    aten::select.int(Tensor(a) self, int dim, SymInt index) -> Tensor(a)
    """

    OP = ops.aten.select.int

    self: torch.Tensor
    dim: int
    index: int


class FatenSliceTensor(Faten):
    """
    aten::slice.Tensor(
        Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1
    ) -> Tensor(a)
    """

    OP = ops.aten.slice.Tensor

    self: torch.Tensor
    dim: int = 0
    start: int | None = None
    end: int | None = None
    step: int = 1


class FatenSplitWithSizesDefault(Faten):
    """
    aten::split_with_sizes(
        Tensor(a -> *) self, SymInt[] split_sizes, int dim=0
    ) -> Tensor(a)[]
    """

    OP = ops.aten.split_with_sizes.default

    self: torch.Tensor
    split_sizes: list[int]
    dim: int = 0


class FatenSqueezeDim(Dim):
    """
    aten::squeeze.dim(Tensor(a) self, int dim) -> Tensor(a)
    """

    OP = ops.aten.squeeze.dim


class FatenSqueezeDims(Faten):
    """
    aten::squeeze.dims(Tensor(a) self, int[] dim) -> Tensor(a)
    """

    OP = ops.aten.squeeze.dims

    self: torch.Tensor
    dim: list[int]


class FatenFlipDefault(Dims):
    """
    aten::flip(Tensor self, int[] dims) -> Tensor
    """

    OP = ops.aten.flip.default


class FatenUnsqueezeDefault(Dim):
    """
    aten::unsqueeze(Tensor(a) self, int dim) -> Tensor(a)
    """

    OP = ops.aten.unsqueeze.default


class FatenCloneDefault(Faten):
    """
    aten::clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor
    """

    OP = ops.aten.clone.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    memory_format: torch.memory_format | None = None


class FatenToCopyDefault(Faten):
    """
    aten::_to_copy(
        Tensor self,
        *,
        ScalarType? dtype=None,
        Layout? layout=None,
        Device? device=None,
        bool? pin_memory=None,
        bool non_blocking=False,
        MemoryFormat? memory_format=None,
    ) -> Tensor
    """

    OP = ops.aten._to_copy.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    non_blocking: bool = False
    memory_format: torch.memory_format | None = None


class FatenViewDefault(Faten):
    """
    aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)
    """

    OP = ops.aten.view.default

    self: torch.Tensor
    size: list[int]


class FatenAliasDefault(Unary):
    """
    aten::alias(Tensor(a) self) -> Tensor(a)
    """

    OP = ops.aten.alias.default
