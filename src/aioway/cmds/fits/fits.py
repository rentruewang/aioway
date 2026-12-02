# Copyright (c) AIoWay Authors - All Rights Reserved

"`Fit`: the epoch loop, train, eval, then checkpoint."

import dataclasses as dcls

from torch import nn, optim

from aioway.cmds.metrics import Metric
from aioway.io import Dset
from aioway.io.weights import WeightStore

from .loops import Eval, Train

__all__ = ["Fit"]


@dcls.dataclass(frozen=True)
class Fit:
    """
    Per epoch: `train`, then `eval`, then save a version to `store`.

    The optimizer is used as is, nothing is rebuilt in the loop.
    `metric` is stateful, so it accumulates over epochs.
    """

    train: Train
    eval: Eval
    epochs: int
    store: WeightStore | None = None
    "Where to save a version each epoch, `None` for no checkpoints."

    def __call__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        loss,
        train_dset: Dset,
        eval_dset: Dset,
        metric: Metric | None = None,
    ) -> list[float]:
        "The eval loss per epoch."

        losses: list[float] = []

        for _ in range(self.epochs):
            self.train(model, optimizer, loss, train_dset)
            losses.append(self.eval(model, loss, eval_dset, metric))

            if self.store is not None:
                self.store.append(model)

        return losses
