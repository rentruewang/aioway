# Copyright (c) AIoWay Authors - All Rights Reserved

from collections import abc as cabc

import torch
from torch import nn, optim

__all__ = ["distill"]


def distill(
    batches: cabc.Iterable,
    teacher: nn.Module,
    student: nn.Module,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
) -> cabc.Generator[float]:
    "Train `student` to match `teacher`, one batch per step. Yields the loss."

    for batch in batches:
        with torch.no_grad():
            expected = teacher(batch)

        loss = loss_fn(student(batch), expected)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        yield loss.item()
