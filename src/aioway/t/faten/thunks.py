# Copyright (c) AIoWay Authors - All Rights Reserved

"An adaptor of `Faten` and `Thunk`, using `Faten` in fake modes, and `FATEN_CALL`, how each `Faten` runs."

import dataclasses as dcls
import typing

import loguru as L

import torch

from aioway._pytrees import find_nested_tensors
from aioway.t.attrs import DType
from aioway.t.guards import is_aten_op
from aioway.t.sessions import Cost
lazy from aioway.t import TorchDispThunk, clone_fake_tensor

from .faten import Faten, _FatenMissing, all_fatens
from .flops import FATEN_FLOPS
from .ir import (
    FatenIndexTensor,
    FatenLocalScalarDenseDefault,
    FatenMaskedScatterDefault,
    FatenNonzeroDefault,
)
from .muxes import FatenMux
from .reprs import FATEN_REPR

__all__ = ["FatenThunk", "find_faten", "FATEN_CALL"]


@typing.final
@dcls.dataclass(frozen=True)
class FatenThunk:
    """
    `FatenThunk` wraps a `Faten` object, which is split out so as to declutter subclasses for `Thunk`.

    `Faten` is a typed argument record of an aten op, the behavior lives in the `FatenMux`es.
    """

    faten: Faten
    """
    The `Faten` object that ends up being selected.
    """

    original: TorchDispThunk
    "The original `TorchDispThunk` from which the `Faten` is translated."

    def __repr__(self) -> str:
        return FATEN_REPR(self.faten)

    def __call__(self):
        # Clone to ensure output is a unique object (in fake mode).
        result = clone_fake_tensor(FATEN_CALL(self.faten))
        # TODO: Memory.
        Cost(time=FATEN_FLOPS(self.faten), memory=0).commit()
        return result

    def inputs(self):
        _, args, kwargs = self.faten.unpack()
        yield from find_nested_tensors((args, kwargs))

    @property
    def func(self):
        return self.original.func

    @property
    def args(self):
        return self.original.args

    @property
    def kwargs(self):
        return self.original.kwargs

    @property
    def ir(self):
        return self.faten.OP

    @classmethod
    def from_thunk(cls, thunk: TorchDispThunk) -> typing.Self | None:
        L.logger.trace("Resolving `Faten` object for {}", thunk)

        # For now, `Faten` only supports aten,
        # because `torchvision`, `torchcodec` rely on real data,
        # they do not have a good `Faten` to implement for now.
        # In those operations, real mode is force enabled right now.
        # See aioway#204 issue.
        if not is_aten_op(thunk.func):
            L.logger.trace("{} is not aten.", thunk)
            return None

        faten = find_faten(thunk)
        L.logger.trace("`Faten` for {} found: {}.", thunk, faten)
        return cls(faten=faten, original=thunk)


def find_faten(dispatch: TorchDispThunk, /) -> Faten:
    """
    Build the `Faten` for the dispatched op, `_FatenMissing` if there's no subclass for it.
    """

    for sub in all_fatens():
        if sub.OP == dispatch.func:
            L.logger.trace(
                "`Faten` class for {} found: `{}`.", dispatch.func, sub.__name__
            )
            return sub(*dispatch.args, **dispatch.kwargs)

    L.logger.trace("No `Faten` class for {}, using `_FatenMissing`.", dispatch.func)
    return _FatenMissing(dispatch.func, dispatch.args, dispatch.kwargs)


# `FATEN_CALL` ====


FATEN_CALL: FatenMux[typing.Any] = FatenMux("call")


# Defaults ====


@FATEN_CALL.default
def _default_call(faten: Faten) -> typing.Any:
    op, args, kwargs = faten.unpack()
    return op(*args, **kwargs)


# Indexing ====


@FATEN_CALL.register(FatenIndexTensor)
def _index_call(f: FatenIndexTensor) -> torch.Tensor:
    # Boolean masking is data dependent. Worst case: every element is selected.
    if _is_bool_mask(f.indices):
        return clone_fake_tensor(f.self)

    return FatenIndexTensor.OP(f.self, f.indices)


def _is_bool_mask(indices: list[torch.Tensor | None]) -> bool:
    if len(indices) != 1 or indices[0] is None:
        return False

    return str(DType.parse(indices[0].dtype)) == "bool"


@FATEN_CALL.register(FatenNonzeroDefault)
def _nonzero_call(f: FatenNonzeroDefault) -> torch.Tensor:
    # Data dependent. Worst case: every element is nonzero.
    return f.self.new_empty((f.self.numel(), f.self.ndim), dtype=torch.long)


@FATEN_CALL.register(FatenMaskedScatterDefault)
def _masked_scatter_call(f: FatenMaskedScatterDefault) -> torch.Tensor:
    # Values are data dependent, the shape is `self` broadcast with `mask`.
    return f.self.new_empty(torch.broadcast_shapes(f.self.shape, f.mask.shape))


# Scalar ====


@FATEN_CALL.register(FatenLocalScalarDenseDefault)
def _local_scalar_dense_call(
    f: FatenLocalScalarDenseDefault,
) -> bool | int | float | complex:
    # `.item()` is data dependent. Placeholder: zero of the dtype.
    dtype = f.self.dtype

    if dtype == torch.bool:
        return False

    if dtype.is_complex:
        return 0j

    if dtype.is_floating_point:
        return 0.0

    return 0
