# Copyright (c) AIoWay Authors - All Rights Reserved

"Discover the domain of data: data -> domain."

import typing
from collections import abc as cabc

import tensordict as td
import torch

from aioway.cmds.nets import float_list_domain, int_list_domain
from aioway.ops import (
    PureDomain,
    tdict_domain,
    float_tensor_domain,
    int_tensor_domain,
    sized_domain,
)
from aioway.t import parse_attr, tcol_to_tdict

__all__ = ["batch_domain", "iter_domain", "domain_of_tensor"]


def batch_domain(item: typing.Any, /) -> PureDomain:
    """
    The domain of a batch, where the first dimension is the batch.

    `NotImplemented` for unknown data.
    """

    if isinstance(item, torch.Tensor):
        return domain_of_tensor(item)

    if td.is_tensor_collection(item):
        tdict = tcol_to_tdict(item)
        return tdict_domain({key: batch_domain(val) for key, val in tdict.items()})

    return NotImplemented


def iter_domain(stream: cabc.Iterable[typing.Any], /) -> PureDomain:
    "The domain shared by every batch in `stream`."

    domains = {batch_domain(item) for item in stream}

    if len(domains) != 1:
        raise ValueError(f"Batches should share 1 domain, got {domains=}.")

    [domain] = domains
    return domain


def domain_of_tensor(tensor: torch.Tensor, /) -> PureDomain:
    """
    The domain of a batched tensor, `[B, ...]`, by the first rule that matches.

    Ranges are not discovered, as they would differ batch by batch.
    """

    for rule in _TENSOR_RULES:
        if (domain := rule(tensor)) is not NotImplemented:
            return domain

    return sized_domain(*tensor.shape[1:])


def _float_item(tensor: torch.Tensor) -> PureDomain:
    if tensor.ndim == 1 and parse_attr(tensor).dtype.family == "float":
        return float_tensor_domain()

    return NotImplemented


def _float_list(tensor: torch.Tensor) -> PureDomain:
    if tensor.ndim > 1 and parse_attr(tensor).dtype.family == "float":
        return float_list_domain(*tensor.shape[1:])

    return NotImplemented


def _int_item(tensor: torch.Tensor) -> PureDomain:
    if tensor.ndim == 1 and parse_attr(tensor).dtype.family == "int":
        return int_tensor_domain()

    return NotImplemented


def _int_list(tensor: torch.Tensor) -> PureDomain:
    if tensor.ndim > 1 and parse_attr(tensor).dtype.family == "int":
        return int_list_domain(*tensor.shape[1:])

    return NotImplemented


_TENSOR_RULES: list[cabc.Callable[[torch.Tensor], PureDomain]] = [
    _float_item,
    _float_list,
    _int_item,
    _int_list,
]
"The rules for `domain_of_tensor`, tried in order, the first match wins."
