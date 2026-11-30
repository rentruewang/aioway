# Copyright (c) AIoWay Authors - All Rights Reserved

"Linear algebra ops (`mm` and `bmm` are in `binary.py`)."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["Addmm", "CdistForward", "PdistForward"]


class _LinalgBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class Addmm(_LinalgBase):
    KEY = ops.aten.addmm.default

    self: torch.Tensor
    mat1: torch.Tensor
    mat2: torch.Tensor
    _: dcls.KW_ONLY
    beta: Scalar = 1
    alpha: Scalar = 1


class CdistForward(_LinalgBase):
    KEY = ops.aten._cdist_forward.default

    x1: torch.Tensor
    x2: torch.Tensor
    p: float
    compute_mode: int | None


class PdistForward(_LinalgBase):
    KEY = ops.aten._pdist_forward.default

    self: torch.Tensor
    p: float = 2.0
