# Copyright (c) AIoWay Authors - All Rights Reserved

"Base `Init` for rebuilding `nn.Module`s."

import abc
import dataclasses as dcls
import typing

import torch

__all__ = ["InitError", "Init", "NoInit"]


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
class _InitDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True, kw_only=True)(cls)


class InitError(Exception):
    "An `Init` failed on one of the module's tensors."


class Init(_InitDclsMixin, abc.ABC):
    "Initializes a tensor in place."

    allow_failure: bool = False

    @typing.final
    def __call__(self, name: str, tensor: torch.Tensor, /) -> None:
        try:
            self.init(name, tensor)
        except Exception as e:
            if self.allow_failure:
                return
            else:
                raise

    @abc.abstractmethod
    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        raise NotImplementedError


class NoInit(Init):
    "Leave the tensor as allocated (uninitialized memory)."

    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        pass
