# Copyright (c) AIoWay Authors - All Rights Reserved

"`FATEN_CALL`, how each `Faten` runs in fake mode."

import typing

import torch

from aioway.t.attrs import DType
lazy from aioway.t import clone_fake_tensor

from .faten import Faten, unpack_faten
from .getitem import FatenIndexTensor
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
