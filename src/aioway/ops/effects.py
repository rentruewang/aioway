# Copyright (c) AIoWay Authors - All Rights Reserved

"Effect `Thunk`s for training: backward and optimizer step."

import typing
from collections import abc as cabc

import torch
from torch import nn, optim
from torch.nn import utils as nn_utils

from aioway.t import TSpec, UnitTSpec, tensor_tspec

from .ops import Thunk

__all__ = ["BackwardThunk", "ClipGradNormThunk", "StepThunk", "TrainStepThunk"]


class BackwardThunk(Thunk):
    """
    Set `module`'s parameter grads to `None`, then backward from `loss`.
    """

    loss: Thunk[torch.Tensor]
    "The loss to backward from."

    module: nn.Module
    "The module whose parameter grads are reset."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [tensor_tspec()]

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return self.module.parameters()

    @property
    @typing.override
    def is_effect(self) -> bool:
        return True

    @typing.override
    def _infer_tspec(self) -> TSpec:
        return UnitTSpec()

    @typing.override
    def execute(self) -> None:
        _backward(self.loss(), self.module)


class ClipGradNormThunk(Thunk):
    """
    Clip `module`'s gradient norm to `max_norm`, after `backward`.
    """

    backward: Thunk
    "The backward to run after (explicit edge)."

    module: nn.Module
    "The module whose grads are clipped."

    max_norm: float
    "The max gradient norm."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [UnitTSpec()]

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return self.module.parameters()

    @property
    @typing.override
    def is_effect(self) -> bool:
        return True

    @typing.override
    def _infer_tspec(self) -> TSpec:
        return UnitTSpec()

    @typing.override
    def execute(self) -> None:
        self.backward()
        nn_utils.clip_grad_norm_(self.module.parameters(), self.max_norm)


class StepThunk(Thunk):
    """
    Step the optimizer, after `backward`.
    """

    backward: Thunk
    "The backward to run after (explicit edge)."

    optimizer: optim.Optimizer
    "The optimizer to step."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [UnitTSpec()]

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return (p for g in self.optimizer.param_groups for p in g["params"])

    @property
    @typing.override
    def is_effect(self) -> bool:
        return True

    @typing.override
    def _infer_tspec(self) -> TSpec:
        return UnitTSpec()

    @typing.override
    def execute(self) -> None:
        self.backward()
        self.optimizer.step()


class TrainStepThunk(Thunk):
    """
    One training step on a batch: `BackwardThunk` then `StepThunk`, fused.
    """

    loss: Thunk[torch.Tensor]
    "The loss to backward from."

    module: nn.Module
    "The module whose parameter grads are reset."

    optimizer: optim.Optimizer
    "The optimizer to step."

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [tensor_tspec()]

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return self.module.parameters()

    @property
    @typing.override
    def is_effect(self) -> bool:
        return True

    @typing.override
    def _infer_tspec(self) -> TSpec:
        return UnitTSpec()

    @typing.override
    def execute(self) -> None:
        _backward(self.loss(), self.module)
        self.optimizer.step()


def _backward(loss: torch.Tensor, module: nn.Module) -> None:
    for param in module.parameters():
        param.grad = None

    loss.backward()
