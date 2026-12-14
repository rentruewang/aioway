# Copyright (c) AIoWay Authors - All Rights Reserved

"`Init`s wrapping `torch.nn.init`."

import typing
from collections import abc as cabc

import torch
from torch.nn import init as nn_init

from .bases import Init

__all__ = ["NnInit"]


type _Mode = typing.Literal["fan_in", "fan_out"]


class NnInit(Init):
    """
    Wraps a `torch.nn.init` function. Ignores the name.

    Use the classmethods (e.g. `NnInit.zeros()`) to create.
    """

    torch_init: cabc.Callable[..., typing.Any]
    "The `torch.nn.init` function, called as `torch_init(tensor, *args, **kwargs)`."

    args: tuple[typing.Any, ...] = ()
    "Positional arguments after the tensor."

    kwargs: frozendict[str, typing.Any] = frozendict()
    "Keyword arguments."

    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        _ = name
        self.torch_init(tensor, *self.args, **self.kwargs)

    # Constant inits ====

    @classmethod
    def constant(cls, val: float) -> typing.Self:
        "Wraps `torch.nn.init.constant_`."

        return cls(torch_init=nn_init.constant_, args=(val,))

    @classmethod
    def zeros(cls) -> typing.Self:
        "Wraps `torch.nn.init.zeros_`."

        return cls(torch_init=nn_init.zeros_)

    @classmethod
    def ones(cls) -> typing.Self:
        "Wraps `torch.nn.init.ones_`."

        return cls(torch_init=nn_init.ones_)

    # Random inits ====

    @classmethod
    def uniform(cls, a: float = 0.0, b: float = 1.0) -> typing.Self:
        "Wraps `torch.nn.init.uniform_`, between `a` and `b`."

        return cls(torch_init=nn_init.uniform_, kwargs=frozendict(a=a, b=b))

    @classmethod
    def normal(cls, mean: float = 0.0, std: float = 1.0) -> typing.Self:
        "Wraps `torch.nn.init.normal_`."

        return cls(torch_init=nn_init.normal_, kwargs=frozendict(mean=mean, std=std))

    @classmethod
    def trunc_normal(
        cls, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0
    ) -> typing.Self:
        "Wraps `torch.nn.init.trunc_normal_`, values outside `[a, b]` are redrawn."

        return cls(
            torch_init=nn_init.trunc_normal_,
            kwargs=frozendict(mean=mean, std=std, a=a, b=b),
        )

    # Fan-scaled inits (at least 2 dims, so no biases nor norms) ====

    @classmethod
    def xavier_uniform(cls, gain: float = 1.0) -> typing.Self:
        "Wraps `torch.nn.init.xavier_uniform_`."

        return cls(torch_init=nn_init.xavier_uniform_, kwargs=frozendict(gain=gain))

    @classmethod
    def xavier_normal(cls, gain: float = 1.0) -> typing.Self:
        "Wraps `torch.nn.init.xavier_normal_`."

        return cls(torch_init=nn_init.xavier_normal_, kwargs=frozendict(gain=gain))

    @classmethod
    def kaiming_uniform(
        cls, a: float = 0.0, mode: _Mode = "fan_in", nonlinearity: str = "leaky_relu"
    ) -> typing.Self:
        "Wraps `torch.nn.init.kaiming_uniform_`."

        return cls(
            torch_init=nn_init.kaiming_uniform_,
            kwargs=frozendict(a=a, mode=mode, nonlinearity=nonlinearity),
        )

    @classmethod
    def kaiming_normal(
        cls, a: float = 0.0, mode: _Mode = "fan_in", nonlinearity: str = "leaky_relu"
    ) -> typing.Self:
        "Wraps `torch.nn.init.kaiming_normal_`."

        return cls(
            torch_init=nn_init.kaiming_normal_,
            kwargs=frozendict(a=a, mode=mode, nonlinearity=nonlinearity),
        )

    @classmethod
    def orthogonal(cls, gain: float = 1.0) -> typing.Self:
        "Wraps `torch.nn.init.orthogonal_`."

        return cls(torch_init=nn_init.orthogonal_, kwargs=frozendict(gain=gain))
