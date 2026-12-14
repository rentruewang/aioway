# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import operator
from collections import abc as cabc

import torch
from torch import nn, optim

from aioway.cmds.cmds import CmdIter, iter_cmd

__all__ = ["distill"]


@iter_cmd()
def distill(
    batches: cabc.Iterator,
    teacher: nn.Module,
    student: nn.Module,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
) -> CmdIter[float]:
    """
    Knowledge distillation: train `student` to match `teacher` on `batches`. Yields the loss per batch.
    """

    return _DistillIter(batches, teacher, student, loss_fn, optimizer)


@dcls.dataclass(eq=False)
class _DistillIter:
    batches: cabc.Iterator
    teacher: nn.Module
    student: nn.Module
    loss_fn: nn.Module
    optimizer: optim.Optimizer

    def __iter__(self):
        return self

    def __next__(self) -> float:
        batch = next(self.batches)

        with torch.no_grad():
            expected = self.teacher(batch)

        loss = self.loss_fn(self.student(batch), expected)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def __length_hint__(self) -> int:
        return operator.length_hint(self.batches)
