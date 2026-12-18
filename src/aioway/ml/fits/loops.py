# Copyright (c) AIoWay Authors - All Rights Reserved

import contextlib
import dataclasses as dcls

import torch
from rich import progress
from torch import nn, optim

from aioway.io import Dset
from aioway.ml.metrics import Metric
from aioway.t import Pair

from .callbacks import Callback, State

__all__ = ["Train", "Eval"]


# train ====


@dcls.dataclass(frozen=True)
class Train:
    """
    One epoch of supervised training over a `Dset`.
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

        with _set_training_mode(model, to=True):
            for step, batch in enumerate(loader, 1):
                value = self.train_step(
                    model, optimizer, loss, batch.input, batch.target
                )

                state = State(model, optimizer, step, value.item())
                for cb in self.callbacks:
                    cb.on_step_end(state)

    def train_step(
        self, model: nn.Module, optimizer: optim.Optimizer, loss, input, target
    ) -> torch.Tensor:
        "Forward, loss, backward, clip, step. Returns the loss."

        value = loss(model(input), target)
        optimizer.zero_grad()
        value.backward()

        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)

        optimizer.step()
        return value


# eval ====


@dcls.dataclass(frozen=True)
class Eval:
    """
    Evaluate. This is part of Train.
    """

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

        metric_update = metric.update if metric is not None else lambda pair: None

        losses: list[float] = []
        with _set_training_mode(model, to=False):
            for batch in loader:
                logits = model(batch.input)
                value = loss(logits, batch.target)
                losses.append(value.item())

                metric_update(
                    Pair(input=logits, target=batch.target, batch_size=[len(logits)])
                )

        return sum(losses) / len(losses)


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
