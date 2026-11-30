# Copyright (c) AIoWay Authors - All Rights Reserved

"Scalar extraction and symbolic shape ops."

import abc
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar
lazy from aioway.t import is_fake_tensor

__all__ = ["SymSizeInt", "SymStrideInt", "SymNumel", "SymStorageOffset", "SymIsContiguous", "LocalScalarDense"]


class _ScalarsBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _SelfDim(_ScalarsBase, abc.ABC):
    self: torch.Tensor
    dim: int


class _Unary(_ScalarsBase, abc.ABC):
    self: torch.Tensor


class SymSizeInt(_SelfDim):
    KEY = ops.aten.sym_size.int


class SymStrideInt(_SelfDim):
    KEY = ops.aten.sym_stride.int


class SymNumel(_Unary):
    KEY = ops.aten.sym_numel.default


class SymStorageOffset(_Unary):
    KEY = ops.aten.sym_storage_offset.default


class SymIsContiguous(_ScalarsBase):
    KEY = ops.aten.sym_is_contiguous.default

    self: torch.Tensor
    memory_format: torch.memory_format = torch.contiguous_format


class LocalScalarDense(_ScalarsBase):
    "`.item()` is data dependent, return a placeholder in fake mode."

    KEY = ops.aten._local_scalar_dense.default

    self: torch.Tensor

    @typing.override
    def ok(self) -> bool:
        return is_fake_tensor(self.self)

    @typing.override
    def forward(self) -> Scalar:
        if self.self.dtype == torch.bool:
            return False

        if self.self.dtype.is_floating_point:
            return 0.0

        if self.self.dtype.is_complex:
            return 0j

        return 0
