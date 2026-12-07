# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch import nn

from aioway.t import RouteFatenMode, fake_flop_counter, fake_mem_tracker, fake_mode


def _peak(mt) -> int:
    return sum(v["Total"] for v in mt.get_tracker_snapshot("peak").values())


def test_nonzero_worst_case():
    with fake_mode(), RouteFatenMode().activate():
        out = torch.nonzero(torch.zeros(4, 3))

    assert out.shape == (12, 2)
    assert out.dtype == torch.long


def test_bool_mask_worst_case():
    with fake_mode(), RouteFatenMode().activate():
        x = torch.zeros(4, 3, 5)
        full = x[torch.zeros(4, 3, dtype=torch.bool)]
        cols = x[:, torch.zeros(3, dtype=torch.bool)]

    assert full.shape == (12, 5)
    assert cols.shape == (4, 3, 5)


def test_int_index():
    with fake_mode(), RouteFatenMode().activate():
        out = torch.zeros(4, 3)[torch.zeros(2, dtype=torch.long)]

    assert out.shape == (2, 3)


def test_item_placeholder():
    with fake_mode(), RouteFatenMode().activate():
        out = torch.zeros(()).item()

    assert out == 1.0


def test_memtracker_sees_decomposed():
    # Reminder: `MemTracker` must sit under `DecomposeAtenMode`,
    # else it only sees `hardswish` and misses its temporaries.
    # hardswish(x) = x * clamp(x + 3, 0, 6) / 6, so the peak holds x + 2 temporaries.
    n = 256 * 1024

    with fake_mem_tracker() as mt:
        torch.ops.aten.hardswish(torch.randn(n))

    assert _peak(mt) == 3 * n * 4


def test_memtracker_bool_mask():
    # Worst case: every element selected.
    with fake_mem_tracker() as mt:
        x = torch.randn(256, 1024)
        x[x > 0]

    numel = 256 * 1024
    assert _peak(mt) == numel * 4 + numel + numel * 4


def test_flop_counter():
    model = nn.Linear(16, 8)

    with fake_flop_counter() as fc:
        model(torch.randn(4, 16))

    assert fc.get_total_flops() == 2 * 4 * 16 * 8
