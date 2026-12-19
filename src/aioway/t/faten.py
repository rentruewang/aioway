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

from aioway._utils import RuleList, SeqRuleList, seq_rule_list

from .overrides import TorchDispCall, TorchDispMode, fake_mode
from .routes import DecomposeAtenMode

__all__ = [
    "FATEN_RULES",
    "RouteFatenMode",
    "fake_mem_tracker",
    "fake_flop_counter",
    "route_faten_mode",
]

aten = torch.ops.aten


# Rules ====

FATEN_RULES: SeqRuleList[TorchDispCall, object] = seq_rule_list()
"Data dependent op -> data independent worst case. The first rule that `handles` the call wins."


def _call_is_func(op: _ops.OpOverload) -> cabc.Callable[[TorchDispCall], bool]:
    return lambda call: call.func is op


def _is_bool_index(call: TorchDispCall) -> bool:
    if call.func is not aten.index.Tensor:
        return False

    _, indices = call.args
    return any(i is not None and i.dtype == torch.bool for i in indices)


@FATEN_RULES.register(_is_bool_index)
def _index(call: TorchDispCall) -> torch.Tensor:
    # Boolean masks are data dependent. Worst case: every element is selected,
    # i.e. a `k` dim mask is `k` long indices, each of the mask's `numel`.
    x, indices = call.args
    out: list[torch.Tensor | None] = []

    for index in indices:
        if index is not None and index.dtype == torch.bool:
            out += [index.new_zeros(index.numel(), dtype=torch.long)] * index.ndim
        else:
            out.append(index)

    return aten.index.Tensor(x, out)


@FATEN_RULES.register(_call_is_func(aten.nonzero.default))
def _nonzero(call: TorchDispCall) -> torch.Tensor:
    # Data dependent. Worst case: every element is nonzero.
    (x,) = call.args
    return x.new_empty((x.numel(), x.ndim), dtype=torch.long)


@FATEN_RULES.register(_call_is_func(aten._unique2.default))
def _unique2(call: TorchDispCall) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Data dependent. Worst case: every element is distinct.
    return _unique2_worst(*call.args, **call.kwargs)


def _unique2_worst(
    x: torch.Tensor, sorted=True, return_inverse=False, return_counts=False
):
    n, long = x.numel(), torch.long
    return (
        x.new_empty(n),
        x.new_empty(x.shape if return_inverse else (0,), dtype=long),
        x.new_empty(n if return_counts else 0, dtype=long),
    )


def _is_repeat_interleave(call: TorchDispCall) -> bool:
    # Data dependent only without `output_size`.
    return (
        _call_is_func(aten.repeat_interleave.Tensor)(call)
        and call.kwargs.get("output_size") is None
    )


@FATEN_RULES.register(_is_repeat_interleave)
def _repeat_interleave(call: TorchDispCall) -> torch.Tensor:
    # Data dependent. Placeholder: each repeated once, like `.item()`'s one.
    [repeats] = call.args
    return repeats.new_empty(repeats.numel())


@FATEN_RULES.register(_call_is_func(aten._local_scalar_dense.default))
def _local_scalar_dense(call: TorchDispCall) -> bool | int | float | complex:
    # `.item()` is data dependent. Placeholder: one of the dtype (zero breaks division).
    (x,) = call.args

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
    Route data dependent `torch.aten` calls to `rules`, the rest run as is.
    Enter it after fake mode, else fake mode raises on these ops first.

    This is used to route things inside aten in fake mode, so canonical usage is:

        with route_faten_mode():
            ...
    """

    rules: RuleList[TorchDispCall, object] = dcls.field(
        default_factory=FATEN_RULES.copy
    )
    "Default a copy of `FATEN_RULES`, s.t. modifying a mode's rules keeps the global."

    @typing.override
    def run(self, call: TorchDispCall) -> object:
        try:
            if (out := self.rules(call)) is not None:
                return out

            return call()
        except Exception as e:
            L.logger.error("{} raises an error.", call)
            raise RuntimeError(f"{call!r}") from e


@ctxl.contextmanager
def route_faten_mode(
    rules: RuleList[TorchDispCall, object] = FATEN_RULES,
) -> cabc.Generator[None]:
    "Fake mode + `RouteFatenMode(rules)`."

    with fake_mode(), RouteFatenMode(rules).activate():
        yield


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
    with route_faten_mode():
        mt.track_external(*track)
        with mt, DecomposeAtenMode().activate():
            yield mt


@ctxl.contextmanager
def fake_flop_counter() -> cabc.Generator[FlopCounterMode]:
    "`torch`'s `FlopCounterMode` on fake tensors, e.g. `.get_total_flops()`."

    fc = FlopCounterMode(display=False)

    # Under decomposition, else the counter misses ops in decompositions.
    with route_faten_mode(), fc, DecomposeAtenMode().activate():
        yield fc
