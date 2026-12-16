# Copyright (c) AIoWay Authors - All Rights Reserved

"The device context, and the memory of devices."

import contextlib as ctxl
import dataclasses as dcls
from collections import abc as cabc

import torch
from torch import nn, optim
from torch.accelerator import memory as tam

from .faten import fake_mem_tracker

__all__ = [
    "MemInfo",
    "MemUsage",
    "active_device",
    "device_mode",
    "mem_info",
    "peak_memory",
    "would_oom",
]


# Device ====


@ctxl.contextmanager
def device_mode(device: str | torch.device) -> cabc.Generator[torch.device]:
    "The default device of new tensors inside. Backed by `torch.device`, read it with `active_device`."

    with torch.device(device) as dev:
        yield dev


def active_device() -> torch.device:
    "The device set by `device_mode`, else `torch`'s default."

    return torch.get_default_device()


# Memory ====


def mem_info(device: str | torch.device | None = None) -> MemInfo:
    "`MemInfo` of `device` (default `active_device()`), whose type must be the accelerator's."

    if device is None:
        device = active_device()

    free, total = tam.get_memory_info(device)
    return MemInfo(free, total)


def peak_memory(
    fn: cabc.Callable[[], object],
    *track: nn.Module | optim.Optimizer | torch.Tensor,
    device: str | torch.device | None = None,
) -> MemUsage:
    "Peak `MemUsage` on `device` (default `active_device()`) of `fn()` under `fake_mem_tracker(*track)`."

    if device is None:
        device = active_device()

    with fake_mem_tracker(*track) as mt:
        fn()

    row = mt.get_tracker_snapshot("peak")[torch.device(device)]
    return MemUsage(
        param=row["Parameter"],
        buffer=row["Buffer"],
        grad=row["Gradient"],
        act=row["Activation"],
        temp=row["Temp"],
        opt=row["Optstate"],
        other=row["Other"],
        total=row["Total"],
    )


def would_oom(
    fn: cabc.Callable[[], object],
    *track: nn.Module | optim.Optimizer | torch.Tensor,
    budget: int | None = None,
    device: str | torch.device | None = None,
) -> bool:
    "Whether the peak of `fn()` exceeds `budget` bytes (default the free memory of `device`)."

    if budget is None:
        budget = mem_info(device).free

    return peak_memory(fn, *track, device=device).total > budget


# Convenient object classes ====


@dcls.dataclass(frozen=True)
class MemInfo:
    "Free and total memory of a device, in bytes."

    free: int
    "Bytes free on the device, across all processes."

    total: int
    "Bytes of the whole device."


@dcls.dataclass(frozen=True)
class MemUsage:
    "Memory by kind, in bytes."

    param: int
    "`nn.Parameter`s."

    buffer: int
    "`nn.Module` buffers."

    grad: int
    "Gradients of the parameters."

    act: int
    "Tensors made in the forward pass."

    temp: int
    "Temporaries of the backward pass."

    opt: int
    "Optimizer states."

    other: int
    "Tracked tensors that fit none above."

    total: int
    "Peak of all kinds together."
