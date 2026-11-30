# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing

import torch
from torch import ops

from aioway.t.attrs import DType
from aioway.t.routes import clone_fake_tensor
from aioway.t.sessions import Cost

from .aten import Aten

__all__ = ["BooleanMasking", "IntSelect"]


class _BaseGetItem(Aten, abc.ABC):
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
        return (
            True
            and len(self.indices) == 1
            and DType.parse(self.indices[0].dtype).family == "bool"
        )

    @typing.override
    def forward(self) -> torch.Tensor:
        # Worst case: every element is selected.
        return clone_fake_tensor(self.self)


class IntSelect(_BaseGetItem):
    KEY = ops.aten.index.Tensor

    def ok(self) -> bool:
        return (
            True
            and len(self.indices) == 1
            and DType.parse(self.indices[0].dtype).family in ["int", "uint"]
        )
