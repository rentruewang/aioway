# Copyright (c) AIoWay Authors - All Rights Reserved

"Effect `Op`s for training: backward and optimizer step."

import abc
import typing
from collections import abc as cabc

import torch
from torch import nn, optim
from torch.nn import utils as nn_utils

from .ops import EffectMixin, Op

__all__ = ["BackwardOp", "ClipGradNormOp", "StepOp", "TrainStepOp"]


class _EffectOp(EffectMixin, Op[None], abc.ABC):
    "Returns nothing (`UnitTSpec`)."


class _ModuleEffectOp(_EffectOp, abc.ABC):
    "Changes `module`'s params (or their grads), synced by default (`parameters()`)."

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module


class BackwardOp(_ModuleEffectOp):
    "`(loss: tensor) -> None`: set `module`'s parameter grads to `None`, then backward from `loss`."

    def forward(self, loss: torch.Tensor) -> None:
        _backward(loss, self.module)


class ClipGradNormOp(_ModuleEffectOp):
    "`(backward: unit) -> None`: clip `module`'s gradient norm to `max_norm`, after `backward`."

    def __init__(self, module: nn.Module, max_norm: float) -> None:
        super().__init__(module)
        self.max_norm = max_norm

    def forward(self, backward: None) -> None:
        nn_utils.clip_grad_norm_(self.module.parameters(), self.max_norm)


class StepOp(_EffectOp):
    "`(backward: unit) -> None`: step the optimizer, after `backward`."

    def __init__(self, optimizer: optim.Optimizer) -> None:
        super().__init__()
        self.optimizer = optimizer

    def forward(self, backward: None) -> None:
        self.optimizer.step()

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        # No submodule, so not `parameters()`.
        return (p for g in self.optimizer.param_groups for p in g["params"])


class TrainStepOp(_ModuleEffectOp):
    "`(loss: tensor) -> None`: `BackwardOp` then `StepOp`, fused."

    def __init__(self, module: nn.Module, optimizer: optim.Optimizer) -> None:
        super().__init__(module)
        self.optimizer = optimizer

    def forward(self, loss: torch.Tensor) -> None:
        _backward(loss, self.module)
        self.optimizer.step()


def _backward(loss: torch.Tensor, module: nn.Module) -> None:
    for param in module.parameters():
        param.grad = None

    loss.backward()
