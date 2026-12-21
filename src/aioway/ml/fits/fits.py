# Copyright (c) AIoWay Authors - All Rights Reserved

"`Fit`: the epoch loop, train, eval, then checkpoint."

import dataclasses as dcls
from collections import abc as cabc

from torch import nn, optim

from aioway.io import Dset
from aioway.io.weights import WeightStore
from aioway.ml.metrics import Metric

from .loops import Eval, Train

__all__ = ["Fit"]


@dcls.dataclass(frozen=True)
class Fit:
    """
    Per epoch: `train`, then `eval`, then save a version to `store`. Yields the eval loss.

    Like a lightning `Trainer`: the settings are fields, the model and data are call arguments.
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
        loss: cabc.Callable,
        train_dset: Dset,
        eval_dset: Dset,
        metric: Metric | None = None,
    ) -> cabc.Generator[float]:
        "The optimizer is used as is. `metric` is stateful, so it accumulates over epochs."

        for _ in range(self.epochs):
            self.train(model, optimizer, loss, train_dset)
            value = self.eval(model, loss, eval_dset, metric)

            if self.store is not None:
                self.store.append(model)

            yield value
