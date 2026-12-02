# Copyright (c) AIoWay Authors - All Rights Reserved

import contextlib
import dataclasses as dcls

import torch
from rich import progress
from torch import nn, optim

from aioway._signs import Param
from aioway.cmds.metrics import Metric
from aioway.io import Dset
from aioway.ops import (
    BackwardOp,
    CallOp,
    ClipGradNormOp,
    DagOpExec,
    EffectOp,
    FuncInputOp,
    GatherOp,
    ModuleThunkOp,
    OpFunc,
    StepOp,
)
from aioway.t import Pair

from .callbacks import Callback, State

__all__ = ["Train", "Eval"]


# train ====


@dcls.dataclass(frozen=True)
class Train:
    """
    One epoch of supervised training over a `Dset`.
    The step is composed once as an `OpFunc` (forward, loss, backward, step), then run per batch.

    More epochs, validation and early stopping are for whoever calls it again.
    """

    batch_size: int
    callbacks: tuple[Callback, ...] = ()
    max_grad_norm: float | None = None
    "Clip the gradient norm to this, `None` for no clipping."
    progress_bar: bool = False

    def __call__(
        self, model: nn.Module, optimizer: optim.Optimizer, loss, dset: Dset
    ) -> None:
        loader = dset.to_dataloader(
            batch_size=self.batch_size, shuffle=True, collate_fn=dset.collate_fn
        )

        if self.progress_bar:
            loader = progress.track(loader)

        train_step = self.train_step(model, optimizer, loss)

        # `DagOpExec`: each `Op` runs once per step, s.t. the forward is shared by step and loss.
        with _set_training_mode(model, to=True), DagOpExec.enable():
            for step, batch in enumerate(loader, 1):
                _, value = train_step(batch.input, batch.target)

                state = State(model, optimizer, step, value.item())
                for cb in self.callbacks:
                    cb.on_step_end(state)

    def train_step(self, model: nn.Module, optimizer: optim.Optimizer, loss) -> OpFunc:
        "`(input, target) -> (None, loss)`, with the backward and step as effects."

        logits = ModuleThunkOp(model, (_input("input"),), {})
        value = CallOp(loss, (logits, _input("target")), {})

        # The backward + step part.
        backward: EffectOp = BackwardOp(value, model)
        if self.max_grad_norm is not None:
            backward = ClipGradNormOp(backward, model, self.max_grad_norm)
        step = StepOp(backward, optimizer)

        return OpFunc(GatherOp((step, value)))


# eval ====


@dcls.dataclass(frozen=True)
class Eval:
    """The loss's mean over a `Dset`'s batches, in eval mode, without gradients: validation and test alike.
    `metric` (e.g. a `ColStatMetric` of `Accuracy`, `F1Score`, ...) is updated in place with `Pair(logits, target)` per batch,
    read it with `compute()`."""

    batch_size: int

    @torch.no_grad()
    def __call__(
        self,
        model: nn.Module,
        loss,
        dset: Dset,
        metric: Metric | None = None,
    ) -> float:
        loader = dset.to_dataloader(
            batch_size=self.batch_size, shuffle=False, collate_fn=dset.collate_fn
        )

        eval_step = self.eval_step(model, loss)

        losses: list[float] = []
        with _set_training_mode(model, to=False), DagOpExec.enable():
            for batch in loader:
                logits, value = eval_step(batch.input, batch.target)
                losses.append(value.item())

                if metric is not None:
                    metric.update(
                        Pair(
                            input=logits, target=batch.target, batch_size=[len(logits)]
                        )
                    )

        return sum(losses) / len(losses)

    def eval_step(self, model: nn.Module, loss) -> OpFunc:
        "`(input, target) -> (logits, loss)`, no effects."

        logits = ModuleThunkOp(model, (_input("input"),), {})
        value = CallOp(loss, (logits, _input("target")), {})
        return OpFunc(GatherOp((logits, value)))


# helpers ====


@contextlib.contextmanager
def _set_training_mode(model: nn.Module, to: bool):
    "The model in training or eval mode inside, its old mode back after."
    was = model.training
    model.train(to)
    try:
        yield
    finally:
        model.train(was)


def _input(name: str) -> FuncInputOp:
    "A placeholder for the step function's `name` argument."
    return FuncInputOp(param=Param.build(name))
