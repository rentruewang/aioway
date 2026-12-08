# Copyright (c) AIoWay Authors - All Rights Reserved

"""
Fake aten: `RouteAtenMode` replaces data dependent `aten` ops with data independent worst cases,
s.t. `FakeTensorMode` can run them, and `torch`'s cost counters can run on fake tensors.
"""

import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

import loguru as L
import torch
from torch import _ops, nn, optim
from torch.distributed._tools.mem_tracker import MemTracker
from torch.utils.flop_counter import FlopCounterMode

from aioway._utils import RegRuleList, reg_rule_list

from .overrides import TorchDispMode, TorchDispThunk, fake_mode
from .routes import DecomposeAtenMode

__all__ = ["FATEN_RULES", "RouteFatenMode", "fake_mem_tracker", "fake_flop_counter"]

aten = torch.ops.aten

FATEN_RULES: RegRuleList[TorchDispThunk, object] = reg_rule_list()
"Data dependent op -> data independent worst case. The first rule that `handles` the thunk wins."


# Rules ====


def _thunk_is_func(op: _ops.OpOverload) -> cabc.Callable[[TorchDispThunk], bool]:
    return lambda thunk: thunk.func is op


def _is_bool_index(thunk: TorchDispThunk) -> bool:
    if thunk.func is not aten.index.Tensor:
        return False

    _, indices = thunk.args
    return any(i is not None and i.dtype == torch.bool for i in indices)


@FATEN_RULES.register_adhoc(_is_bool_index)
def _index(thunk: TorchDispThunk) -> torch.Tensor:
    # Boolean masks are data dependent. Worst case: every element is selected,
    # i.e. a `k` dim mask is `k` long indices, each of the mask's `numel`.
    x, indices = thunk.args
    out: list[torch.Tensor | None] = []

    for index in indices:
        if index is not None and index.dtype == torch.bool:
            out += [index.new_zeros(index.numel(), dtype=torch.long)] * index.ndim
        else:
            out.append(index)

    return aten.index.Tensor(x, out)


@FATEN_RULES.register_adhoc(_thunk_is_func(aten.nonzero.default))
def _nonzero(thunk: TorchDispThunk) -> torch.Tensor:
    # Data dependent. Worst case: every element is nonzero.
    (x,) = thunk.args
    return x.new_empty((x.numel(), x.ndim), dtype=torch.long)


@FATEN_RULES.register_adhoc(_thunk_is_func(aten._local_scalar_dense.default))
def _local_scalar_dense(thunk: TorchDispThunk) -> bool | int | float | complex:
    # `.item()` is data dependent. Placeholder: one of the dtype (zero breaks division).
    (x,) = thunk.args

    if x.dtype == torch.bool:
        return True
    elif x.dtype.is_complex:
        return 1 + 0j
    elif x.dtype.is_floating_point:
        return 1.0
    else:
        return 1


# Mode ====


@dcls.dataclass
class RouteFatenMode(TorchDispMode):
    """
    Route data dependent `torch.aten` calls to `FATEN_RULES`, the rest run as is.
    Enter it after fake mode, else fake mode raises on these ops first.

    This is used to route things inside aten in fake mode, so canonical usage is:

        with fake_mode(), RouteFatenMode().activate():
            ...
    """

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        try:
            if (out := FATEN_RULES(thunk)) is not NotImplemented:
                return out

            return thunk()
        except Exception as e:
            L.logger.error("{} raises an error.", thunk)
            raise RuntimeError(f"{thunk!r}") from e


# Cost ====


@ctxl.contextmanager
def fake_mem_tracker(
    *track: nn.Module | optim.Optimizer | torch.Tensor,
) -> cabc.Generator[MemTracker]:
    """
    `torch`'s `MemTracker` on fake tensors, e.g. `.get_tracker_snapshot("peak")`.
    `track` (params, buffers, optimizer states) are counted even if created outside.
    """

    mt = MemTracker()

    # Under decomposition, else the tracker misses temporaries of decomposed ops.
    with fake_mode(), RouteFatenMode().activate():
        mt.track_external(*track)
        with mt, DecomposeAtenMode().activate():
            yield mt


@ctxl.contextmanager
def fake_flop_counter() -> cabc.Generator[FlopCounterMode]:
    "`torch`'s `FlopCounterMode` on fake tensors, e.g. `.get_total_flops()`."

    fc = FlopCounterMode(display=False)

    # Under decomposition, else the counter misses ops in decompositions.
    with fake_mode(), RouteFatenMode().activate(), fc, DecomposeAtenMode().activate():
        yield fc
