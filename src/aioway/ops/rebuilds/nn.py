# Copyright (c) AIoWay Authors - All Rights Reserved

"`Init`s wrapping `torch.nn.init`."

import typing

import torch
from torch.nn import init as nn_init

from .bases import Init

__all__ = [
    "ConstantInit",
    "ZerosInit",
    "OnesInit",
    "UniformInit",
    "NormalInit",
    "TruncNormalInit",
    "XavierUniformInit",
    "XavierNormalInit",
    "KaimingUniformInit",
    "KaimingNormalInit",
    "OrthogonalInit",
]


class ConstantInit(Init):
    "Wraps `torch.nn.init.constant_`."

    val: float
    "The fill value."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.constant_(tensor, self.val)


class ZerosInit(Init):
    "Wraps `torch.nn.init.zeros_`."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.zeros_(tensor)


class OnesInit(Init):
    "Wraps `torch.nn.init.ones_`."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.ones_(tensor)


# Random inits ====


class UniformInit(Init):
    "Wraps `torch.nn.init.uniform_`."

    a: float = 0.0
    "Lower bound."

    b: float = 1.0
    "Upper bound."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.uniform_(tensor, a=self.a, b=self.b)


class NormalInit(Init):
    "Wraps `torch.nn.init.normal_`."

    mean: float = 0.0
    "Mean of the normal distribution."

    std: float = 1.0
    "Standard deviation of the normal distribution."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.normal_(tensor, mean=self.mean, std=self.std)


class TruncNormalInit(Init):
    "Wraps `torch.nn.init.trunc_normal_`."

    mean: float = 0.0
    "Mean of the normal distribution."

    std: float = 1.0
    "Standard deviation of the normal distribution."

    a: float = -2.0
    "Lower cutoff, values below are redrawn."

    b: float = 2.0
    "Upper cutoff, values above are redrawn."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.trunc_normal_(tensor, mean=self.mean, std=self.std, a=self.a, b=self.b)


# Fan-scaled inits (at least 2 dims, so no biases nor norms) ====


class XavierUniformInit(Init):
    "Wraps `torch.nn.init.xavier_uniform_`."

    gain: float = 1.0
    "Scaling factor."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.xavier_uniform_(tensor, gain=self.gain)


class XavierNormalInit(Init):
    "Wraps `torch.nn.init.xavier_normal_`."

    gain: float = 1.0
    "Scaling factor."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.xavier_normal_(tensor, gain=self.gain)


class KaimingUniformInit(Init):
    "Wraps `torch.nn.init.kaiming_uniform_`."

    a: float = 0.0
    "Negative slope of the rectifier after this layer (only for `leaky_relu`)."

    mode: typing.Literal["fan_in", "fan_out"] = "fan_in"
    "`fan_in` preserves the variance in the forward pass, `fan_out` in the backward."

    nonlinearity: str = "leaky_relu"
    "The activation after this layer, used to pick the gain."

    def init(self, tensor: torch.Tensor, /) -> None:
        nonlinearity: typing.Any = self.nonlinearity
        nn_init.kaiming_uniform_(
            tensor, a=self.a, mode=self.mode, nonlinearity=nonlinearity
        )


class KaimingNormalInit(Init):
    "Wraps `torch.nn.init.kaiming_normal_`."

    a: float = 0.0
    "Negative slope of the rectifier after this layer (only for `leaky_relu`)."

    mode: typing.Literal["fan_in", "fan_out"] = "fan_in"
    "`fan_in` preserves the variance in the forward pass, `fan_out` in the backward."

    nonlinearity: str = "leaky_relu"
    "The activation after this layer, used to pick the gain."

    def init(self, tensor: torch.Tensor, /) -> None:
        nonlinearity: typing.Any = self.nonlinearity
        nn_init.kaiming_normal_(
            tensor, a=self.a, mode=self.mode, nonlinearity=nonlinearity
        )


class OrthogonalInit(Init):
    "Wraps `torch.nn.init.orthogonal_`."

    gain: float = 1.0
    "Scaling factor."

    def init(self, tensor: torch.Tensor, /) -> None:
        nn_init.orthogonal_(tensor, gain=self.gain)
