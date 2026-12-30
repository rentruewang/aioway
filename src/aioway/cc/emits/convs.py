# Copyright (c) AIoWay Authors - All Rights Reserved

"Convolution emitters."

import functools

import torch
from torch import nn

from aioway._utils import is_list_of
from aioway.ops import Op, func_from_thunk, wrap_nn_op
from aioway.t import (
    TSpec,
    fake_mode,
    float_tensor_tspec,
    range_of,
    shape_of,
)

from ._utils import Activation, linear_tree, observ_op
from .emitters import Emit, EmitKey

__all__ = ["ImageRegressorEmit"]


class ImageRegressorEmit(Emit):
    """
    The emitter for images -> regression.
    """

    channels: int | list[int]
    "The channel sizes."

    kernels: int | list[int]
    "The kernel sizes."

    strides: int | list[int]
    "The stride sizes."

    activation: str = "relu"
    "The non linear activation to use."

    def _validate(self) -> None:
        _ = self._size

    def __len__(self) -> int:
        return self._size

    @property
    def key(self) -> EmitKey:
        return EmitKey(
            observ=float_tensor_tspec(),
            action=float_tensor_tspec(),
        )

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        if range_of(observ) is None:
            return NotImplemented

        # Observation should be [C, H, W].
        ins = shape_of(observ)
        if ins is None or ins.ndim != 3:
            return NotImplemented

        outs = shape_of(action)
        if outs is None or outs.ndim != 1:
            return NotImplemented

        activation = Activation(self.activation).nn_type

        out_channels = self._as_list(self.channels)
        in_channels = [ins[0], *out_channels[:-1]]
        kernels = self._as_list(self.kernels)
        strides = self._as_list(self.strides)

        op = observ_op()

        for i in range(len(self)):
            conv = nn.Conv2d(
                in_channels=in_channels[i],
                out_channels=out_channels[i],
                kernel_size=kernels[i],
                stride=strides[i],
            )
            op = wrap_nn_op(activation(), wrap_nn_op(conv, op))

        # Run a fake sample through the convs, for their output shape.
        with fake_mode():
            sim_out = func_from_thunk(op)(torch.zeros(1, *ins))

        # Flattens, then a linear final layer.
        return func_from_thunk(linear_tree(op, sim_out.shape[1:], outs.torch()))

    @functools.cached_property
    def _size(self) -> int:

        len_list = [
            self._get_len(s)
            for s in [
                self.channels,
                self.kernels,
                self.strides,
            ]
        ]
        len_set = {l for l in len_list if l > 0}

        if len(len_set) != 1:
            raise ValueError("Unequal sizes.")

        return list(len_set)[0]

    @staticmethod
    def _get_len(item) -> int:
        if isinstance(item, int):
            return 0
        if is_list_of(int)(item):
            return len(item)
        raise ValueError

    def _as_list(self, item: int | list[int]) -> list[int]:
        if isinstance(item, list):
            assert len(item) == self._size
            return item

        if isinstance(item, int):
            return [item] * self._size

        raise RuntimeError("Unreachable.")
