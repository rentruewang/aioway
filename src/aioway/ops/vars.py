# Copyright (c) AIoWay Authors - All Rights Reserved

import typing
from collections import abc as cabc

import torch

from .domains import Domain, ItemDomain, NotNullDomain, tensor_domain
from .ops import PureOp

__all__ = ["ValueOp", "TensorOp"]


class ValueOp[T](PureOp[T]):
    """
    The `Op` that wraps any value.
    """

    value: T
    "Any value that is wrapped."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return []

    @typing.override
    def _infer_domain(self) -> Domain:
        return NotNullDomain()

    @typing.override
    def execute(self) -> T:
        return self.value

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()


class TensorOp(PureOp[torch.Tensor]):
    """
    The `Op` that just holds a `torch.Tensor`.
    """

    tensor: torch.Tensor
    """
    The tensor that this `Op` holds.
    """

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return []

    @typing.override
    def _infer_domain(self) -> ItemDomain:
        return tensor_domain()

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.tensor

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()
