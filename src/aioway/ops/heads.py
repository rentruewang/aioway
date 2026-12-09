# Copyright (c) AIoWay Authors - All Rights Reserved

"HF `transformers` task heads as ops."

import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

import torch
import transformers

from aioway.t import RouteFatenMode, TorchDispThunk, fake_mode

__all__ = ["Autos", "AltBoolFatenMode", "alt_bool_fake_mode", "from_fake_pretrained"]


@dcls.dataclass
class AltBoolFatenMode(RouteFatenMode):
    """
    `RouteFatenMode`, but a bool `.item()` alternates `True` / `False`,
    s.t. data dependent loops (e.g. `while mask.any(): resample`) exit.
    """

    _next: bool = dcls.field(default=True, init=False, repr=False)

    @typing.override
    def run(self, thunk: TorchDispThunk) -> object:
        if thunk.func is torch.ops.aten._local_scalar_dense.default:
            (x,) = thunk.args

            if x.dtype == torch.bool:
                out, self._next = self._next, not self._next
                return out

        return super().run(thunk)


@ctxl.contextmanager
def alt_bool_fake_mode() -> cabc.Generator[None]:
    "Fake mode + `AltBoolFatenMode`, for models whose init calls `.item()`."

    with fake_mode(), AltBoolFatenMode().activate():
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
