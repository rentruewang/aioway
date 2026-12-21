# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch import nn

from aioway.t import (
    nn_module_register_forward_hook,
    nn_module_register_forward_pre_hook,
    register_module_forward_hook,
)


class _Scale(nn.Module):
    def forward(self, x, *, k=1):
        return x * k


def test_global_kwargs():
    seen = []
    with register_module_forward_hook(
        lambda m, args, kwargs, out: seen.append(kwargs), with_kwargs=True
    ):
        _Scale()(torch.ones(1), k=2)
    assert seen == [{"k": 2}]


def test_module_kwargs():
    seen = []
    module = _Scale()
    with (
        nn_module_register_forward_pre_hook(
            module, lambda m, args, kwargs: seen.append(kwargs), with_kwargs=True
        ),
        nn_module_register_forward_hook(
            module, lambda m, args, kwargs, out: seen.append(kwargs), with_kwargs=True
        ),
    ):
        module(torch.ones(1), k=3)
    assert seen == [{"k": 3}, {"k": 3}]
