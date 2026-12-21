# Copyright (c) AIoWay Authors - All Rights Reserved

"Effect `Op`s for training: backward and optimizer step, as in plain `torch`."

import typing
from collections import abc as cabc

import torch
from torch import optim
from torch.nn import utils as nn_utils

from aioway.t import RouteFatenMode, fake_mode, register_module_forward_hook

from .execs import direct_op_exec, set_executor
from .ops import EffectMixin, Op, OpThunk, Thunk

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


# Thunks (custom `sync`) ====


class _OptimizerOp(EffectMixin, Op[None]):
    "An effect on `optimizer`'s parameters."

    def __init__(self, optimizer: optim.Optimizer) -> None:
        super().__init__()
        self.optimizer = optimizer


class _OptimizerThunk(OpThunk[None]):
    "Syncs on the optimizer's parameters."

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        assert isinstance(self.op, _OptimizerOp)
        return _params(self.op.optimizer)


class _BackwardThunk(OpThunk[None]):
    """
    Syncs on the parameters of the modules computing `loss` (their `.grad` is written).

    Found by running `loss` in fake mode, with a global forward hook. The parameters are the real ones.
    """

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        [loss, *_] = self.args
        assert isinstance(loss, Thunk), type(loss)
        params: set[torch.Tensor] = set()
        hook = lambda module, input, output: params.update(module.parameters())

        with (
            fake_mode(),
            RouteFatenMode().activate(),
            set_executor(direct_op_exec),
            register_module_forward_hook(hook),
        ):
            loss()

        return params


class _TrainStepThunk(_BackwardThunk):
    "Syncs on the parameters computing `loss`, and the optimizer's parameters."

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        assert isinstance(self.op, _OptimizerOp)
        return (*super().sync(), *_params(self.op.optimizer))


# Ops ====


class BackwardOp(EffectMixin, Op[None]):
    "`loss.backward()`. Grads accumulate until `StepOp` resets them."

    THUNK = _BackwardThunk

    @typing.override
    def forward(self, loss: torch.Tensor) -> None:
        loss.backward()


class ClipGradNormOp(_OptimizerOp):
    "Clip the gradient norm of `optimizer`'s parameters to `max_norm`, after `backward` (an explicit edge)."

    THUNK = _OptimizerThunk

    def __init__(self, optimizer: optim.Optimizer, max_norm: float) -> None:
        super().__init__(optimizer)
        self.max_norm = max_norm

    @typing.override
    def forward(self, backward: None) -> None:
        nn_utils.clip_grad_norm_(_params(self.optimizer), self.max_norm)


class StepOp(_OptimizerOp):
    "Step the optimizer then reset its grads, after `backward` (an explicit edge)."

    THUNK = _OptimizerThunk

    @typing.override
    def forward(self, backward: None) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad()


class TrainStepOp(_OptimizerOp):
    "One training step on a batch: `BackwardOp` then `StepOp`, fused."

    THUNK = _TrainStepThunk

    @typing.override
    def forward(self, loss: torch.Tensor) -> None:
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()


# Utilities ====


def backward_thunk(loss: Thunk[torch.Tensor]) -> OpThunk[None]:
    "`loss.backward()`, as a `Thunk`."
    return BackwardOp().thunk(loss)


def clip_grad_norm_thunk(
    backward: Thunk, optimizer: optim.Optimizer, max_norm: float
) -> OpThunk[None]:
    "Clip the gradient norm of `optimizer`'s parameters after `backward`, as a `Thunk`."
    return ClipGradNormOp(optimizer, max_norm).thunk(backward)


def step_thunk(backward: Thunk, optimizer: optim.Optimizer) -> OpThunk[None]:
    "Step `optimizer` after `backward`, as a `Thunk`."
    return StepOp(optimizer).thunk(backward)


def train_step_thunk(
    loss: Thunk[torch.Tensor], optimizer: optim.Optimizer
) -> OpThunk[None]:
    "`backward_thunk` then `step_thunk`, fused, as a `Thunk`."
    return TrainStepOp(optimizer).thunk(loss)


def _params(optimizer: optim.Optimizer) -> list[torch.Tensor]:
    return [p for g in optimizer.param_groups for p in g["params"]]
