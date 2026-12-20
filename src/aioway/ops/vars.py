# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import torch

from .ops import Thunk

__all__ = ["ValueThunk", "TensorThunk"]


class ValueThunk[T](Thunk[T]):
    """
    The `Thunk` that wraps any value.
    """

    value: T
    "Any value that is wrapped."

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

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.tensor

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()
