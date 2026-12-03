# Copyright (c) AIoWay Authors - All Rights Reserved

"`FATEN_FLOPS`, the number of unit operations of each `Faten`, a device independent cost heuristic."

import torch

from .binary import (
    FatenAddScalar,
    FatenAddTensor,
    FatenBmmDefault,
    FatenDivScalar,
    FatenDivTensor,
    FatenEqScalar,
    FatenEqTensor,
    FatenFloorDivideDefault,
    FatenGeScalar,
    FatenGeTensor,
    FatenGtScalar,
    FatenGtTensor,
    FatenLeScalar,
    FatenLeTensor,
    FatenLtScalar,
    FatenLtTensor,
    FatenMmDefault,
    FatenMulScalar,
    FatenMulTensor,
    FatenNeScalar,
    FatenNeTensor,
    FatenSubScalar,
    FatenSubTensor,
    _Binary,
)
from .faten import Faten
from .getitem import FatenIndexTensor
from .muxes import FatenMux

__all__ = ["FATEN_FLOPS"]

FATEN_FLOPS: FatenMux[int] = FatenMux("flops")
"""
Unit operations: 1 per multiply-add, 1 per elementwise op.
Scale per device later.
"""


# Defaults ====


@FATEN_FLOPS.default
def _default_flops(faten: Faten) -> int:
    # TODO: Formulas for the rest of the core ops.
    return 0


# Linear algebra ====


@FATEN_FLOPS.register(FatenMmDefault, FatenBmmDefault)
def _matmul_flops(f: FatenMmDefault | FatenBmmDefault) -> int:
    # (b) * m * k * n multiply-adds.
    return f.self.numel() * f.mat2.shape[-1]


# Binary ====


@FATEN_FLOPS.register(
    FatenAddTensor,
    FatenAddScalar,
    FatenSubTensor,
    FatenSubScalar,
    FatenMulTensor,
    FatenMulScalar,
    FatenDivTensor,
    FatenDivScalar,
    FatenFloorDivideDefault,
    FatenEqTensor,
    FatenEqScalar,
    FatenNeTensor,
    FatenNeScalar,
    FatenGeTensor,
    FatenGeScalar,
    FatenGtTensor,
    FatenGtScalar,
    FatenLeTensor,
    FatenLeScalar,
    FatenLtTensor,
    FatenLtScalar,
)
def _binary_flops(f: _Binary) -> int:
    return _broadcast_shape(f.self, f.other).numel()


def _broadcast_shape(lhs, rhs) -> torch.Size:
    match isinstance(lhs, torch.Tensor), isinstance(rhs, torch.Tensor):
        case True, True:
            return torch.broadcast_shapes(lhs.shape, rhs.shape)
        case True, False:
            return lhs.shape
        case False, True:
            return rhs.shape
        case _:
            return torch.Size([])


# Indexing ====


@FATEN_FLOPS.register(FatenIndexTensor)
def _index_flops(f: FatenIndexTensor) -> int:
    # Worst case: every element is selected.
    return f.self.numel()
