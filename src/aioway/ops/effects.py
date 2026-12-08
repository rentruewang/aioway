# Copyright (c) AIoWay Authors - All Rights Reserved

"`EffectOp`s for training: backward and optimizer step."

import typing
from collections import abc as cabc

import torch
from torch import nn, optim
from torch.nn import utils as nn_utils

from .domains import Domain, UnitDomain, tensor_domain

from .ops import EffectOp, Op

__all__ = ["BackwardOp", "ClipGradNormOp", "StepOp", "TrainStepOp"]


class BackwardOp(EffectOp):
    """
    Set `module`'s parameter grads to `None`, then backward from `loss`.
    """

    loss: Op[torch.Tensor]
    "The loss to backward from."

    module: nn.Module
    "The module whose parameter grads are reset."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [tensor_domain()]

    @typing.override
    def execute(self) -> None:
        _backward(self.loss(), self.module)


class ClipGradNormOp(EffectOp):
    """
    Clip `module`'s gradient norm to `max_norm`, after `backward`.
    """

    backward: EffectOp
    "The backward to run after (explicit edge)."

    module: nn.Module
    "The module whose grads are clipped."

    max_norm: float
    "The max gradient norm."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [UnitDomain()]

    @typing.override
    def execute(self) -> None:
        self.backward()
        nn_utils.clip_grad_norm_(self.module.parameters(), self.max_norm)


class StepOp(EffectOp):
    """
    Step the optimizer, after `backward`.
    """

    backward: EffectOp
    "The backward to run after (explicit edge)."

    optimizer: optim.Optimizer
    "The optimizer to step."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [UnitDomain()]

    @typing.override
    def execute(self) -> None:
        self.backward()
        self.optimizer.step()


class TrainStepOp(EffectOp):
    """
    One training step on a batch: `BackwardOp` then `StepOp`, fused.
    """

    loss: Op[torch.Tensor]
    "The loss to backward from."

    module: nn.Module
    "The module whose parameter grads are reset."

    optimizer: optim.Optimizer
    "The optimizer to step."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [tensor_domain()]

    @typing.override
    def execute(self) -> None:
        _backward(self.loss(), self.module)
        self.optimizer.step()


def _backward(loss: torch.Tensor, module: nn.Module) -> None:
    for param in module.parameters():
        param.grad = None

    loss.backward()
