# Copyright (c) AIoWay Authors - All Rights Reserved

"Effect `Op`s for training: backward and optimizer step, as in plain `torch`."

import typing
from collections import abc as cabc

import torch
from torch import optim
from torch.nn import utils as nn_utils

from .ops import EffectMixin, Op
from .thunks import Thunk, thunk

__all__ = [
    "BackwardOp",
    "ClipGradNormOp",
    "StepOp",
    "TrainStepOp",
    "backward_thunk",
    "clip_grad_norm_thunk",
    "step_thunk",
    "train_step_thunk",
]


# Ops ====


class _OptimizerOp(EffectMixin, Op[None]):
    "An effect on `optimizer`'s parameters."

    def __init__(self, optimizer: optim.Optimizer) -> None:
        super().__init__()
        self.optimizer = optimizer

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return _params(self.optimizer)


class BackwardOp(EffectMixin, Op[None]):
    "`loss.backward()`. Grads accumulate until `StepOp` resets them."

    @typing.override
    def forward(self, loss: torch.Tensor) -> None:
        loss.backward()


class ClipGradNormOp(_OptimizerOp):
    "Clip the gradient norm of `optimizer`'s parameters to `max_norm`, after `backward` (an explicit edge)."

    def __init__(self, optimizer: optim.Optimizer, max_norm: float) -> None:
        super().__init__(optimizer)
        self.max_norm = max_norm

    @typing.override
    def forward(self, backward: None) -> None:
        nn_utils.clip_grad_norm_(_params(self.optimizer), self.max_norm)


class StepOp(_OptimizerOp):
    "Step the optimizer then reset its grads, after `backward` (an explicit edge)."

    @typing.override
    def forward(self, backward: None) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad()


class TrainStepOp(_OptimizerOp):
    "One training step on a batch: `BackwardOp` then `StepOp`, fused."

    @typing.override
    def forward(self, loss: torch.Tensor) -> None:
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()


# Utilities ====


def backward_thunk(loss: Thunk[torch.Tensor]) -> Thunk[None]:
    "`loss.backward()`, as a `Thunk`."
    return thunk(BackwardOp(), loss)


def clip_grad_norm_thunk(
    backward: Thunk, optimizer: optim.Optimizer, max_norm: float
) -> Thunk[None]:
    "Clip the gradient norm of `optimizer`'s parameters after `backward`, as a `Thunk`."
    return thunk(ClipGradNormOp(optimizer, max_norm), backward)


def step_thunk(backward: Thunk, optimizer: optim.Optimizer) -> Thunk[None]:
    "Step `optimizer` after `backward`, as a `Thunk`."
    return thunk(StepOp(optimizer), backward)


def train_step_thunk(
    loss: Thunk[torch.Tensor], optimizer: optim.Optimizer
) -> Thunk[None]:
    "`backward_thunk` then `step_thunk`, fused, as a `Thunk`."
    return thunk(TrainStepOp(optimizer), loss)


def _params(optimizer: optim.Optimizer) -> list[torch.Tensor]:
    return [p for g in optimizer.param_groups for p in g["params"]]
