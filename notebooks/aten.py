# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import contextlib as ctxl

# %%
import torch
from torch import nn

from aioway.t import (
    DecomposeAtenMode,
    PrintTorchDisp,
    PrintTorchFunc,
    RouteFatenMode,
    fake_mode,
)


# %%
@ctxl.contextmanager
def track_torch_fake_thunks():
    with fake_mode(), RouteFatenMode().activate(), DecomposeAtenMode().activate():
        yield


# %%
dispatch_print = PrintTorchDisp()
function_print = PrintTorchFunc()

# %%
with fake_mode():
    a = torch.randn(3, 4)
    b = torch.randn(3, 4)

# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    a + b

# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    c = a + b
    d = a + c
    e = a + d
    f = d + b
    g = e + f


# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    3 - a

# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    a[a > 0]

# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    torch.stack([a, a, a])

# %%
with track_torch_fake_thunks(), dispatch_print.activate():
    torch.cat([a, a, a], dim=-1)

# %%
with fake_mode():
    a = torch.randn(5).requires_grad_()
    b = torch.randn(5).requires_grad_()

# %%
s = (a + 2 * b).sum()

# %%
with dispatch_print.activate(), function_print.activate():
    s.backward()

# %%
with dispatch_print.activate(), function_print.activate():
    s.flatten()

# %%
with fake_mode():
    input = torch.zeros(100, 100)
    with dispatch_print.activate(), function_print.activate():
        nn.Flatten()(input)
