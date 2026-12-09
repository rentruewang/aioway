# Copyright (c) AIoWay Authors - All Rights Reserved

"HF auto classes, built in fake mode."

import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

import torch
import transformers

from aioway.t import RouteFatenMode, TorchDispThunk, fake_mode

__all__ = ["Autos", "HfRouteFatenMode", "from_fake_pretrained", "hf_fake_mode"]


@dcls.dataclass
class HfRouteFatenMode(RouteFatenMode):
    """
    `RouteFatenMode` plus worst cases HF needs:
    a bool `.item()` alternates `True` / `False`, s.t. data dependent loops (e.g. `while mask.any(): resample`) exit;
    `unique` and `repeat_interleave` get data independent sizes.
    """

    _next: bool = dcls.field(default=True, init=False, repr=False)

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        aten = torch.ops.aten

        if thunk.func is aten._local_scalar_dense.default:
            (x,) = thunk.args

            if x.dtype == torch.bool:
                out, self._next = self._next, not self._next
                return out

        if thunk.func is aten._unique2.default:
            return _unique2(*thunk.args, **thunk.kwargs)

        if thunk.func is aten.repeat_interleave.Tensor:
            if thunk.kwargs.get("output_size") is None:
                (repeats,) = thunk.args
                # Placeholder: each repeated once.
                return repeats.new_empty(repeats.numel())

        return super().run(thunk)


def _unique2(x: torch.Tensor, sorted=True, return_inverse=False, return_counts=False):
    # Worst case: every element is distinct.
    n, long = x.numel(), torch.long
    return (
        x.new_empty(n),
        x.new_empty(x.shape if return_inverse else (0,), dtype=long),
        x.new_empty(n if return_counts else 0, dtype=long),
    )


@ctxl.contextmanager
def hf_fake_mode() -> cabc.Generator[None]:
    "Fake mode + `HfRouteFatenMode`, for models calling data dependent ops (e.g. `.item()` in init)."

    with fake_mode(), HfRouteFatenMode().activate():
        yield


@dcls.dataclass(frozen=True)
class Autos:
    "Strategy for a head's HF auto classes, and the fake mode to build it in."

    model: type
    "E.g. `transformers.AutoModelForSequenceClassification`."

    tokenizer: type
    "E.g. `transformers.AutoTokenizer`, `transformers.AutoImageProcessor`."

    fake_mode: cabc.Callable[[], typing.ContextManager] = fake_mode
    "Entered while building the model. Default plain fake mode."


def from_fake_pretrained(name: str, autos: Autos) -> tuple[typing.Any, typing.Any]:
    "`(model, tokenizer)` of checkpoint `name`: real config and tokenizer, model built in fake mode (no weights)."

    config = transformers.AutoConfig.from_pretrained(name)

    with autos.fake_mode():
        model = autos.model.from_config(config)

    tokenizer = autos.tokenizer.from_pretrained(name)
    return model, tokenizer
