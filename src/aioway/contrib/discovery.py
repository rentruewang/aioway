# Copyright (c) AIoWay Authors - All Rights Reserved

"Discover the tspec of data: data -> tspec."

import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.t import (
    TSpec,
    dtype_tspec,
    sized_tspec,
    tcol_to_tdict,
    tdict_tspec,
    tensor_tspec,
)

__all__ = ["batch_tspec", "iter_tspec", "tspec_of_tensor"]


def batch_tspec(item: typing.Any, /) -> TSpec:
    """
    The tspec of a batch, where the first dimension is the batch.

    `NotImplemented` for unknown data.
    """

    if isinstance(item, torch.Tensor):
        return tspec_of_tensor(item)

    if td.is_tensor_collection(item):
        tdict = tcol_to_tdict(item)
        return tdict_tspec({key: batch_tspec(val) for key, val in tdict.items()})

    return NotImplemented


def iter_tspec(stream: cabc.Iterable[typing.Any], /) -> TSpec:
    "The tspec shared by every batch in `stream`."

    tspecs = {batch_tspec(item) for item in stream}

    if len(tspecs) != 1:
        raise ValueError(f"Batches should share 1 tspec, got {tspecs=}.")

    [tspec] = tspecs
    return tspec


def tspec_of_tensor(tensor: torch.Tensor, /) -> TSpec:
    """
    The tspec of a batched tensor, `[B, ...]`: its shape and dtype.

    Ranges are not discovered, as they would differ batch by batch.
    """

    item = tensor_tspec() & dtype_tspec(tensor.dtype)
    return sized_tspec(*tensor.shape[1:], inner=item)
