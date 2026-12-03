# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of the remaining core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten

from ._bases import Dim, Unary

__all__ = [
    "FatenCdistForwardDefault",
    "FatenPdistForwardDefault",
    "FatenFftR2cDefault",
    "FatenFftC2rDefault",
    "FatenSymSizeInt",
    "FatenSymIsContiguousDefault",
    "FatenSymNumelDefault",
    "FatenSymStorageOffsetDefault",
    "FatenSymStrideInt",
    "FatenResizeDefault",
    "FatenLocalScalarDenseDefault",
]


# Distance ====


class FatenCdistForwardDefault(Faten):
    """
    aten::_cdist_forward(Tensor x1, Tensor x2, float p, int? compute_mode) -> Tensor
    """

    OP = ops.aten._cdist_forward.default

    x1: torch.Tensor
    x2: torch.Tensor
    p: float
    compute_mode: int | None


class FatenPdistForwardDefault(Faten):
    """
    aten::_pdist_forward(Tensor self, float p=2) -> Tensor
    """

    OP = ops.aten._pdist_forward.default

    self: torch.Tensor
    p: float = 2


# FFT ====


class FatenFftR2cDefault(Faten):
    """
    aten::_fft_r2c(Tensor self, int[] dim, int normalization, bool onesided) -> Tensor
    """

    OP = ops.aten._fft_r2c.default

    self: torch.Tensor
    dim: list[int]
    normalization: int
    onesided: bool


class FatenFftC2rDefault(Faten):
    """
    aten::_fft_c2r(
        Tensor self, int[] dim, int normalization, SymInt last_dim_size
    ) -> Tensor
    """

    OP = ops.aten._fft_c2r.default

    self: torch.Tensor
    dim: list[int]
    normalization: int
    last_dim_size: int


# Symbolic ====


class FatenSymSizeInt(Dim):
    """
    aten::sym_size.int(Tensor self, int dim) -> SymInt
    """

    OP = ops.aten.sym_size.int


class FatenSymIsContiguousDefault(Faten):
    """
    aten::sym_is_contiguous(
        Tensor self, MemoryFormat memory_format=contiguous_format
    ) -> SymBool
    """

    OP = ops.aten.sym_is_contiguous.default

    self: torch.Tensor
    memory_format: torch.memory_format = torch.contiguous_format


class FatenSymNumelDefault(Unary):
    """
    aten::sym_numel(Tensor self) -> SymInt
    """

    OP = ops.aten.sym_numel.default


class FatenSymStorageOffsetDefault(Unary):
    """
    aten::sym_storage_offset(Tensor self) -> SymInt
    """

    OP = ops.aten.sym_storage_offset.default


class FatenSymStrideInt(Dim):
    """
    aten::sym_stride.int(Tensor self, int dim) -> SymInt
    """

    OP = ops.aten.sym_stride.int


# Scalar ====


class FatenResizeDefault(Faten):
    """
    aten::resize_(
        Tensor(a!) self, SymInt[] size, *, MemoryFormat? memory_format=None
    ) -> Tensor(a!)
    """

    OP = ops.aten.resize_.default

    self: torch.Tensor
    size: list[int]
    _: dcls.KW_ONLY
    memory_format: torch.memory_format | None = None


class FatenLocalScalarDenseDefault(Unary):
    """
    aten::_local_scalar_dense(Tensor self) -> Scalar
    """

    OP = ops.aten._local_scalar_dense.default
