# Copyright (c) AIoWay Authors - All Rights Reserved

"Commands of `aioway.ml`."

from collections import abc as cabc

import torch
from torch import nn, optim
from torch.utils import data as du

from aioway.io import Dset
from aioway.io.weights import WeightStore
from aioway.ml import (
    CaptumAttrTask,
    CaptumConceptTask,
    CaptumInfluenceTask,
    DistillIter,
    Eval,
    FitIter,
    Idx,
    Metric,
    Train,
)

from .cmds import func_cmd, iter_cmd

__all__ = [
    "fit",
    "distill",
    "create_idx",
    "explain_attr",
    "explain_concept",
    "explain_influence",
]


@iter_cmd()
def fit(
    model: nn.Module,
    optimizer: optim.Optimizer,
    loss: cabc.Callable,
    train_dset: Dset,
    eval_dset: Dset,
    metric: Metric | None = None,
    *,
    train: Train,
    eval: Eval,
    epochs: int,
    store: WeightStore | None = None,
) -> FitIter:
    "Per epoch: train, eval, checkpoint. Yields the eval loss, see `FitIter`."

    return FitIter(
        model,
        optimizer,
        loss,
        train_dset,
        eval_dset,
        metric,
        train=train,
        eval=eval,
        epochs=epochs,
        store=store,
    )


@iter_cmd()
def distill(
    batches: cabc.Iterator,
    teacher: nn.Module,
    student: nn.Module,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
) -> DistillIter:
    """
    Knowledge distillation: train `student` to match `teacher` on `batches`. Yields the loss per batch.
    """

    return DistillIter(batches, teacher, student, loss_fn, optimizer)


@func_cmd()
def create_idx(idx: Idx, dset: Dset, /, *, batch_size: int = 1024) -> Idx:
    "Add every batch of `dset` (`[n, dim]` tensors) to `idx`, then return it."

    loader = dset.to_dataloader(batch_size=batch_size, collate_fn=dset.collate_fn)

    for batch in loader:
        idx.add(batch)

    return idx


@func_cmd()
def explain_attr(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumAttrTask.Strategy,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each feature's attribution over `dset`, see `CaptumAttrTask`."

    return CaptumAttrTask(cfg, batch_size=batch_size)(dset, module)


@func_cmd()
def explain_concept(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumConceptTask.Strategy,
    concepts: dict[str, du.Dataset],
    random: du.Dataset,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each concept's score per layer over `dset`, see `CaptumConceptTask`."

    task = CaptumConceptTask(cfg, concepts, random, batch_size=batch_size)
    return task(dset, module)


@func_cmd()
def explain_influence(
    dset: du.Dataset,
    module: nn.Module,
    cfg: CaptumInfluenceTask.Strategy,
    corpus: du.Dataset,
    batch_size: int = 256,
) -> torch.Tensor:
    "Each corpus example's influence on `dset`, see `CaptumInfluenceTask`."

    return CaptumInfluenceTask(cfg, corpus, batch_size=batch_size)(dset, module)
