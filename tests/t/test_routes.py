# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import typing

import torch
from torch import nn

from aioway.t import (
    DecomposeAtenMode,
    TorchDispMode,
    TorchDispThunk,
    fake_mode,
    is_aten_op,
    is_core_aten_op,
)


@dcls.dataclass
class _NonCoreSpy(TorchDispMode):
    "Capture non core aten ops."

    seen: set = dcls.field(default_factory=set)

    def __len__(self):
        return len(self.seen)

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        if is_aten_op(thunk.func) and not is_core_aten_op(thunk.func):
            self.seen.add(thunk.func)
        return thunk()


def test_decompose_aten_into_core():
    model = nn.Sequential(
        nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 4)
    )
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    spy = _NonCoreSpy()

    with fake_mode(), spy.activate(), DecomposeAtenMode().activate():
        loss = nn.functional.cross_entropy(
            model(torch.randn(5, 8)), torch.zeros(5, dtype=torch.long)
        )
        loss.backward()
        optim.step()

    # Only mutations without a decomposition (e.g. SGD's `add_`) are left.
    assert all(op._schema.is_mutable for op in spy.seen), spy.seen
