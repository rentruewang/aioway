# Copyright (c) AIoWay Authors - All Rights Reserved

import functools
from collections import abc as cabc

import pytest
import torch
from torch import nn

from aioway.t import (
    MemInfo,
    active_device,
    device_mode,
    mem_info,
    peak_memory,
    would_oom,
)


def test_mode():
    with device_mode("meta"):
        assert active_device() == torch.device("meta")
        assert torch.empty(1).device.type == "meta"

    assert active_device() == torch.device("cpu")


def test_mode_nested():
    with device_mode("meta"):
        with device_mode("cpu"):
            assert active_device().type == "cpu"

        assert active_device().type == "meta"


def test_info(accel: list):
    assert mem_info() == MemInfo(free=30, total=100)
    assert accel == [torch.device("cpu")]


def test_info_device(accel: list):
    mem_info("cuda:1")
    assert accel == ["cuda:1"]


def test_peak(model: nn.Module, step: cabc.Callable):
    usage = peak_memory(step, model)

    assert usage.param > 0
    assert usage.total >= usage.param


def test_peak_batch(model: nn.Module, step: cabc.Callable):
    small = peak_memory(step, model)
    large = peak_memory(functools.partial(step, 64), model)

    assert large.total > small.total


@pytest.mark.parametrize("budget, oom", [(1, True), (10**9, False)])
def test_oom_budget(model: nn.Module, step: cabc.Callable, budget: int, oom: bool):
    assert would_oom(step, model, budget=budget) == oom


@pytest.mark.parametrize("size, oom", [(1, True), (10**9, False)])
def test_oom_free(
    model: nn.Module, step: cabc.Callable, free: cabc.Callable, size: int, oom: bool
):
    free(size)
    assert would_oom(step, model) == oom


# Fixtures ====


@pytest.fixture
def model() -> nn.Module:
    return nn.Linear(4, 4)


@pytest.fixture
def step(model: nn.Module) -> cabc.Callable[[int], object]:
    return lambda batch=2: model(torch.randn(batch, 4)).sum().backward()


@pytest.fixture
def accel(monkeypatch: pytest.MonkeyPatch) -> list:
    "Fakes the accelerator, returns the devices it was asked about."

    seen = []

    def get_memory_info(device):
        seen.append(device)
        return 30, 100

    monkeypatch.setattr("aioway.t.devices.tam.get_memory_info", get_memory_info)
    return seen


@pytest.fixture
def free(monkeypatch: pytest.MonkeyPatch) -> cabc.Callable[[int], None]:
    "Fakes the free memory of the default device."

    def set_free(size: int):
        monkeypatch.setattr(
            "aioway.t.devices.mem_info", lambda _=None: MemInfo(size, 100)
        )

    return set_free
