# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing

import torch
from torch import ops

from aioway.t.attrs import DType
from aioway.t.sessions import Cost
lazy from aioway.t import clone_fake_tensor

from .faten import Faten

__all__ = ["BooleanMasking", "IntSelect"]


class _BaseGetItem(Faten, abc.ABC):
    self: torch.Tensor
    indices: list[torch.Tensor]

    def __hash__(self) -> int:
        return id(self)

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=self.self.numel(), memory=0)


class BooleanMasking(_BaseGetItem):
    KEY = ops.aten.index.Tensor

    def ok(self) -> bool:
        if len(self.indices) != 1:
            return False

        return str(DType.parse(self.indices[0].dtype)) == "bool"

    @typing.override
    def forward(self) -> torch.Tensor:
        # Worst case: every element is selected.
        return clone_fake_tensor(self.self)


class IntSelect(_BaseGetItem):
    KEY = ops.aten.index.Tensor

    def ok(self) -> bool:
        if len(self.indices) != 1:
            return False

        return str(DType.parse(self.indices[0].dtype)) in ["int32", "int64"]
