# Copyright (c) AIoWay Authors - All Rights Reserved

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


def _fn(model: nn.Module, batch: int = 2):
    return lambda: model(torch.randn(batch, 4)).sum().backward()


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


def test_info(monkeypatch: pytest.MonkeyPatch):
    seen = []

    def fake(device):
        seen.append(device)
        return 30, 100

    monkeypatch.setattr("aioway.t.devices.tam.get_memory_info", fake)

    assert mem_info() == MemInfo(free=30, total=100)
    assert seen == [torch.device("cpu")]


def test_info_device(monkeypatch: pytest.MonkeyPatch):
    seen = []
    monkeypatch.setattr(
        "aioway.t.devices.tam.get_memory_info", lambda d: seen.append(d) or (1, 2)
    )

    mem_info("cuda:1")
    assert seen == ["cuda:1"]


def test_peak():
    model = nn.Linear(4, 4)
    usage = peak_memory(_fn(model), model)

    assert usage.param > 0
    assert usage.total >= usage.param


def test_peak_batch():
    model = nn.Linear(4, 4)

    small = peak_memory(_fn(model, 2), model)
    large = peak_memory(_fn(model, 64), model)

    assert large.total > small.total


def test_oom_budget():
    model = nn.Linear(4, 4)

    assert would_oom(_fn(model), model, budget=1)
    assert not would_oom(_fn(model), model, budget=10**9)


def test_oom_free(monkeypatch: pytest.MonkeyPatch):
    model = nn.Linear(4, 4)

    _free(monkeypatch, 1)
    assert would_oom(_fn(model), model)

    _free(monkeypatch, 10**9)
    assert not would_oom(_fn(model), model)


# Utilities ====


def _free(monkeypatch: pytest.MonkeyPatch, free: int):
    monkeypatch.setattr("aioway.t.devices.mem_info", lambda _=None: MemInfo(free, 100))
