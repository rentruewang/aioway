# Copyright (c) AIoWay Authors - All Rights Reserved

"Commands of `aioway.ml`."

from collections import abc as cabc

import torch
from torch import nn, optim
from torch.utils import data as du

from aioway.io import Dset, WeightStore
from aioway.ml import (
    CaptumAttrTask,
    CaptumConceptTask,
    CaptumInfluenceTask,
    Eval,
    Fit,
    Idx,
    Metric,
    Train,
)
from aioway.ml import distill as ml_distill

from .cmds import func_cmd, iter_cmd

__all__ = [
    "fit",
    "train_model",
    "eval_model",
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
) -> cabc.Iterator[float]:
    "Per epoch: train, eval, checkpoint. Yields the eval loss, see `Fit`."

    return Fit(train, eval, epochs, store)(
        model, optimizer, loss, train_dset, eval_dset, metric
    )


@func_cmd()
def train_model(
    model: nn.Module,
    optimizer: optim.Optimizer,
    loss: cabc.Callable,
    dset: Dset,
    *,
    batch_size: int,
    max_grad_norm: float | None = None,
) -> None:
    "One epoch of training, see `Train`."

    Train(batch_size, max_grad_norm=max_grad_norm)(model, optimizer, loss, dset)


@func_cmd()
def eval_model(
    model: nn.Module,
    loss: cabc.Callable,
    dset: Dset,
    metric: Metric | None = None,
    *,
    batch_size: int,
) -> float:
    "The mean loss over `dset`, see `Eval`."

    return Eval(batch_size)(model, loss, dset, metric)


@iter_cmd()
def distill(
    batches: cabc.Iterable,
    teacher: nn.Module,
    student: nn.Module,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
) -> cabc.Iterator[float]:
    """
    Knowledge distillation: train `student` to match `teacher` on `batches`. Yields the loss per batch.
    """

    return ml_distill(batches, teacher, student, loss_fn, optimizer)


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
