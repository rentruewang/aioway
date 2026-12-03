# Copyright (c) AIoWay Authors - All Rights Reserved

"`FATEN_CALL`, how each `Faten` runs in fake mode."

import typing

import torch

from aioway.t.attrs import DType
lazy from aioway.t import clone_fake_tensor

from .faten import Faten, unpack_faten
from .getitem import FatenIndexTensor, FatenMaskedScatterDefault, FatenNonzeroDefault
from .misc import FatenLocalScalarDenseDefault
from .muxes import FatenMux

__all__ = ["FATEN_CALL"]

FATEN_CALL: FatenMux[typing.Any] = FatenMux("call")


# Defaults ====


@FATEN_CALL.default
def _default_call(faten: Faten) -> typing.Any:
    op, args, kwargs = unpack_faten(faten)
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
