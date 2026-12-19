# Copyright (c) AIoWay Authors - All Rights Reserved

"Discover the tspec of data: data -> tspec."

import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.cc.emits import float_list_tspec, int_list_tspec
from aioway.t import (
    TSpec,
    float_tensor_tspec,
    int_tensor_tspec,
    parse_attr,
    sized_tspec,
    tcol_to_tdict,
    tdict_tspec,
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
    The tspec of a batched tensor, `[B, ...]`, by the first rule that matches.

    Ranges are not discovered, as they would differ batch by batch.
    """

    for rule in _TENSOR_RULES:
        if (tspec := rule(tensor)) is not NotImplemented:
            return tspec

    return sized_tspec(*tensor.shape[1:])


def _float_item(tensor: torch.Tensor) -> TSpec:
    if tensor.ndim == 1 and parse_attr(tensor).dtype.family == "float":
        return float_tensor_tspec()

    return NotImplemented


def _float_list(tensor: torch.Tensor) -> TSpec:
    if tensor.ndim > 1 and parse_attr(tensor).dtype.family == "float":
        return float_list_tspec(*tensor.shape[1:])

    return NotImplemented


def _int_item(tensor: torch.Tensor) -> TSpec:
    if tensor.ndim == 1 and parse_attr(tensor).dtype.family == "int":
        return int_tensor_tspec()

    return NotImplemented


def _int_list(tensor: torch.Tensor) -> TSpec:
    if tensor.ndim > 1 and parse_attr(tensor).dtype.family == "int":
        return int_list_tspec(*tensor.shape[1:])

    return NotImplemented


_TENSOR_RULES: list[cabc.Callable[[torch.Tensor], TSpec]] = [
    _float_item,
    _float_list,
    _int_item,
    _int_list,
]
"The rules for `tspec_of_tensor`, tried in order, the first match wins."
