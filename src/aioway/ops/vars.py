# Copyright (c) AIoWay Authors - All Rights Reserved

import typing
from collections import abc as cabc

import torch

from aioway.t import ItemTSpec, NotNullTSpec, TSpec, tensor_tspec

from .ops import Thunk

__all__ = ["ValueThunk", "TensorThunk"]


class ValueThunk[T](Thunk[T]):
    """
    The `Thunk` that wraps any value.
    """

    value: T
    "Any value that is wrapped."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return []

    @typing.override
    def _infer_tspec(self) -> TSpec:
        return NotNullTSpec()

    @typing.override
    def execute(self) -> T:
        return self.value

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()


class TensorThunk(Thunk[torch.Tensor]):
    """
    The `Thunk` that just holds a `torch.Tensor`.
    """

    tensor: torch.Tensor
    """
    The tensor that this `Thunk` holds.
    """

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return []

    @typing.override
    def _infer_tspec(self) -> ItemTSpec:
        return tensor_tspec()

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.tensor

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()
