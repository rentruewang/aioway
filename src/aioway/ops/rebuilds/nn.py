# Copyright (c) AIoWay Authors - All Rights Reserved

"`Init`s wrapping `torch.nn.init`."

import abc
import typing

import torch
from torch.nn import init as nn_init

from .bases import Init

__all__ = [
    "NnInit",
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


class NnInit(Init, abc.ABC):
    "Base for `Init`s wrapping `torch.nn.init`. Ignores the name."

    @typing.final
    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        _ = name
        self._torch_nn_init(tensor)

    @abc.abstractmethod
    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        raise NotImplementedError


class ConstantInit(NnInit):
    "Wraps `torch.nn.init.constant_`."

    val: float
    "The fill value."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.constant_(tensor, self.val)


class ZerosInit(NnInit):
    "Wraps `torch.nn.init.zeros_`."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.zeros_(tensor)


class OnesInit(NnInit):
    "Wraps `torch.nn.init.ones_`."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.ones_(tensor)


# Random inits ====


class UniformInit(NnInit):
    "Wraps `torch.nn.init.uniform_`."

    a: float = 0.0
    "Lower bound."

    b: float = 1.0
    "Upper bound."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.uniform_(tensor, a=self.a, b=self.b)


class NormalInit(NnInit):
    "Wraps `torch.nn.init.normal_`."

    mean: float = 0.0
    "Mean of the normal distribution."

    std: float = 1.0
    "Standard deviation of the normal distribution."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.normal_(tensor, mean=self.mean, std=self.std)


class TruncNormalInit(NnInit):
    "Wraps `torch.nn.init.trunc_normal_`."

    mean: float = 0.0
    "Mean of the normal distribution."

    std: float = 1.0
    "Standard deviation of the normal distribution."

    a: float = -2.0
    "Lower cutoff, values below are redrawn."

    b: float = 2.0
    "Upper cutoff, values above are redrawn."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.trunc_normal_(tensor, mean=self.mean, std=self.std, a=self.a, b=self.b)


# Fan-scaled inits (at least 2 dims, so no biases nor norms) ====


class XavierUniformInit(NnInit):
    "Wraps `torch.nn.init.xavier_uniform_`."

    gain: float = 1.0
    "Scaling factor."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.xavier_uniform_(tensor, gain=self.gain)


class XavierNormalInit(NnInit):
    "Wraps `torch.nn.init.xavier_normal_`."

    gain: float = 1.0
    "Scaling factor."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.xavier_normal_(tensor, gain=self.gain)


class KaimingUniformInit(NnInit):
    "Wraps `torch.nn.init.kaiming_uniform_`."

    a: float = 0.0
    "Negative slope of the rectifier after this layer (only for `leaky_relu`)."

    mode: typing.Literal["fan_in", "fan_out"] = "fan_in"
    "`fan_in` preserves the variance in the forward pass, `fan_out` in the backward."

    nonlinearity: str = "leaky_relu"
    "The activation after this layer, used to pick the gain."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nonlinearity: typing.Any = self.nonlinearity
        nn_init.kaiming_uniform_(
            tensor, a=self.a, mode=self.mode, nonlinearity=nonlinearity
        )


class KaimingNormalInit(NnInit):
    "Wraps `torch.nn.init.kaiming_normal_`."

    a: float = 0.0
    "Negative slope of the rectifier after this layer (only for `leaky_relu`)."

    mode: typing.Literal["fan_in", "fan_out"] = "fan_in"
    "`fan_in` preserves the variance in the forward pass, `fan_out` in the backward."

    nonlinearity: str = "leaky_relu"
    "The activation after this layer, used to pick the gain."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nonlinearity: typing.Any = self.nonlinearity
        nn_init.kaiming_normal_(
            tensor, a=self.a, mode=self.mode, nonlinearity=nonlinearity
        )


class OrthogonalInit(NnInit):
    "Wraps `torch.nn.init.orthogonal_`."

    gain: float = 1.0
    "Scaling factor."

    def _torch_nn_init(self, tensor: torch.Tensor, /) -> None:
        nn_init.orthogonal_(tensor, gain=self.gain)
