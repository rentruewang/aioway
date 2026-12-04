# Copyright (c) AIoWay Authors - All Rights Reserved

"An adaptor of `Faten` and `Thunk`, using `Faten` in fake modes, and `FATEN_CALL`, how each `Faten` runs."

import dataclasses as dcls
import typing

import loguru as L
import torch

from aioway._pytrees import find_nested_tensors
from aioway.t.guards import is_aten_op
from aioway.t.sessions import Cost
lazy from aioway.t import TorchDispThunk, clone_fake_tensor

from .faten import Faten, all_fatens
from .flops import FATEN_FLOPS
from .ir import (
    FatenIndexTensor,
    FatenLocalScalarDenseDefault,
    FatenNonzeroDefault,
)
from .muxes import FatenMux, FatenUnknown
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
    Build the `Faten` for the dispatched op, `FatenUnknown` if there's no subclass for it.
    """

    for sub in all_fatens():
        if sub.OP == dispatch.func:
            L.logger.trace(
                "`Faten` class for {} found: `{}`.", dispatch.func, sub.__name__
            )
            return sub(*dispatch.args, **dispatch.kwargs)

    L.logger.trace("No `Faten` class for {}, using `FatenUnknown`.", dispatch.func)
    return FatenUnknown(dispatch.func, dispatch.args, dispatch.kwargs)


# `FATEN_CALL` ====


FATEN_CALL: FatenMux[typing.Any] = FatenMux("call")


# Unknown ====


@FATEN_CALL.unknown
def _unknown_call(faten: Faten) -> typing.Any:
    # Most of the ops work in fake mode, so no need to change them.
    op, args, kwargs = faten.unpack()
    return op(*args, **kwargs)


# Indexing ====


@FATEN_CALL.register(FatenIndexTensor)
def _index_call(f: FatenIndexTensor) -> torch.Tensor:
    # Boolean masks are data dependent. Worst case: every element is selected,
    # i.e. a `k` dim mask is `k` long indices, each of the mask's `numel`.
    indices: list[torch.Tensor | None] = []

    for index in f.indices:
        if index is not None and index.dtype == torch.bool:
            indices += [index.new_zeros(index.numel(), dtype=torch.long)] * index.ndim
        else:
            indices.append(index)

    return FatenIndexTensor.OP(f.self, indices)


@FATEN_CALL.register(FatenNonzeroDefault)
def _nonzero_call(f: FatenNonzeroDefault) -> torch.Tensor:
    # Data dependent. Worst case: every element is nonzero.
    return f.self.new_empty((f.self.numel(), f.self.ndim), dtype=torch.long)


# Scalar ====


@FATEN_CALL.register(FatenLocalScalarDenseDefault)
def _local_scalar_dense_call(
    f: FatenLocalScalarDenseDefault,
) -> bool | int | float | complex:
    # `.item()` is data dependent. Placeholder: one of the dtype (zero breaks division).
    dtype = f.self.dtype

    if dtype == torch.bool:
        return True

    elif dtype.is_complex:
        return 1 + 0j

    elif dtype.is_floating_point:
        return 1.0

    else:
        return 1
