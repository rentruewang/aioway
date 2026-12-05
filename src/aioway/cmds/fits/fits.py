# Copyright (c) AIoWay Authors - All Rights Reserved

"`FitIter`: the epoch loop, train, eval, then checkpoint."

import dataclasses as dcls
from collections import abc as cabc

from torch import nn, optim

from aioway.cmds.cmds import iter_cmd
from aioway.cmds.metrics import Metric
from aioway.io import Dset
from aioway.io.weights import WeightStore

from .loops import Eval, Train

__all__ = ["FitIter"]


@iter_cmd()
@dcls.dataclass(eq=False)
class FitIter:
    """
    Per epoch: `train`, then `eval`, then save a version to `store`. Yields the eval loss.

    The optimizer is used as is, nothing is rebuilt in the loop.
    `metric` is stateful, so it accumulates over epochs.
    """

    model: nn.Module
    optimizer: optim.Optimizer
    loss: cabc.Callable
    train_dset: Dset
    eval_dset: Dset
    metric: Metric | None = None
    _: dcls.KW_ONLY
    train: Train
    eval: Eval
    epochs: int
    store: WeightStore | None = None
    "Where to save a version each epoch, `None` for no checkpoints."
    done: int = dcls.field(default=0, init=False)
    "Epochs run so far."

    def __iter__(self):
        return self

    def __next__(self) -> float:
        if self.done >= self.epochs:
            raise StopIteration

        self.train(self.model, self.optimizer, self.loss, self.train_dset)
        value = self.eval(self.model, self.loss, self.eval_dset, self.metric)

        if self.store is not None:
            self.store.append(self.model)

        self.done += 1
        return value

    def __length_hint__(self) -> int:
        return self.epochs - self.done
