# Copyright (c) AIoWay Authors - All Rights Reserved

import enum

import torch
from torch import nn

from aioway._signs import call_param
from aioway.ops import FuncInputThunk, Thunk, wrap_nn_op
from aioway.t import float_tensor_tspec

__all__ = ["observ_op", "linear_tree", "Activation"]


def observ_op() -> FuncInputThunk[torch.Tensor]:
    "The placeholder for the observation, the input of the emitted `OpFunc`."

    return FuncInputThunk(param=call_param("observ"), tspec=float_tensor_tspec())


def linear_tree(
    input: Thunk[torch.Tensor], in_shape: torch.Size, out_shape: torch.Size
) -> Thunk:
    """
    `Linear` from `in_shape` to `out_shape`, both without the batch dimension.

    Flattens the input and unflattens the output if they are not 1D.
    """

    if len(in_shape) != 1:
        input = wrap_nn_op(nn.Flatten(), input)

    op = wrap_nn_op(nn.Linear(in_shape.numel(), out_shape.numel()), input)

    if len(out_shape) != 1:
        op = wrap_nn_op(nn.Unflatten(-1, out_shape), op)

    return op


class Activation(enum.StrEnum):
    """
    The activation enum.
    """

    RELU = "relu"
    RELU6 = "relu6"
    CELU = "celu"
    GELU = "gelu"
    SIGMOID = "sigmoid"
    TANH = "tanh"

    @property
    def nn_type(self) -> type[nn.Module]:
        "Convert from the `Activation` to `nn.Module` type."

        match self:
            case self.RELU:
                return nn.ReLU
            case self.RELU6:
                return nn.ReLU6
            case self.CELU:
                return nn.CELU
            case self.GELU:
                return nn.GELU
            case self.SIGMOID:
                return nn.Sigmoid
            case self.TANH:
                return nn.Tanh

        raise NotImplementedError(self)
