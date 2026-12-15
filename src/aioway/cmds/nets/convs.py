# Copyright (c) AIoWay Authors - All Rights Reserved

"Convolution emitters."

import functools

import torch
from torch import nn

from aioway._utils import is_list_of
from aioway.ops import OpFunc, wrap_nn_op
from aioway.t import SeqDomain, fake_mode, sized_domain, strip_refine

from ._utils import Activation, linear_tree, observ_op
from .domains import family_of, range_of
from .emitters import Emit, EmitKey

__all__ = ["ImageRegressorEmitter"]


class ImageRegressorEmitter(Emit[SeqDomain, SeqDomain]):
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
            strip_refine(sized_domain(-1, -1, -1)), strip_refine(sized_domain(-1))
        )

    def emit(self, observ: SeqDomain, action: SeqDomain, /) -> OpFunc:
        if family_of(observ) != "float" or range_of(observ) is None:
            return NotImplemented

        if family_of(action) != "float":
            return NotImplemented

        # Observation should be [C, H, W].
        shape = observ.shape.torch()

        activation = Activation(self.activation).nn_type

        out_channels = self._as_list(self.channels)
        in_channels = [shape[0], *out_channels[:-1]]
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
            sim_out = OpFunc(op)(torch.zeros(1, *shape))

        # Flattens, then a linear final layer.
        return OpFunc(linear_tree(op, sim_out.shape[1:], action.shape.torch()))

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
