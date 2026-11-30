# Copyright (c) AIoWay Authors - All Rights Reserved

"Tensor creation and copy ops."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["EmptyMemoryFormat", "EmptyStrided", "Full", "FullLike", "ScalarTensor", "ArangeStartStep", "Rand", "Randn", "Randperm", "Clone", "Copy", "ToCopy", "FillScalar", "Resize"]


class _CreationBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _Factory(_CreationBase, abc.ABC):
    size: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class EmptyMemoryFormat(_CreationBase):
    KEY = ops.aten.empty.memory_format

    size: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    memory_format: torch.memory_format | None = None


class EmptyStrided(_CreationBase):
    KEY = ops.aten.empty_strided.default

    size: list[int]
    stride: list[int]
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class Full(_CreationBase):
    KEY = ops.aten.full.default

    size: list[int]
    fill_value: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class FullLike(_CreationBase):
    KEY = ops.aten.full_like.default

    self: torch.Tensor
    fill_value: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    memory_format: torch.memory_format | None = None


class ScalarTensor(_CreationBase):
    KEY = ops.aten.scalar_tensor.default

    s: Scalar
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class ArangeStartStep(_CreationBase):
    KEY = ops.aten.arange.start_step

    start: Scalar
    end: Scalar
    step: Scalar = 1
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class Rand(_Factory):
    KEY = ops.aten.rand.default


class Randn(_Factory):
    KEY = ops.aten.randn.default


class Randperm(_CreationBase):
    KEY = ops.aten.randperm.default

    n: int
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = torch.int64
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None


class Clone(_CreationBase):
    KEY = ops.aten.clone.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    memory_format: torch.memory_format | None = None


class Copy(_CreationBase):
    KEY = ops.aten.copy.default

    self: torch.Tensor
    src: torch.Tensor
    non_blocking: bool = False


class ToCopy(_CreationBase):
    KEY = ops.aten._to_copy.default

    self: torch.Tensor
    _: dcls.KW_ONLY
    dtype: torch.dtype | None = None
    layout: torch.layout | None = None
    device: torch.device | None = None
    pin_memory: bool | None = None
    non_blocking: bool = False
    memory_format: torch.memory_format | None = None


class FillScalar(_CreationBase):
    KEY = ops.aten.fill.Scalar

    self: torch.Tensor
    value: Scalar


class Resize(_CreationBase):
    KEY = ops.aten.resize_.default

    self: torch.Tensor
    size: list[int]
    _: dcls.KW_ONLY
    memory_format: torch.memory_format | None = None
