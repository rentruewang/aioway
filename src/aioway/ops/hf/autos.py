# Copyright (c) AIoWay Authors - All Rights Reserved

"HF auto classes, built in fake mode."

import contextlib as ctxl
import dataclasses as dcls
import itertools
import typing
from collections import abc as cabc

import torch
import transformers

from aioway._utils import RegRuleList, reg_rule_list
from aioway.t import FATEN_RULES, TorchDispThunk, fake_mode, route_faten_mode

from .rules import HEAD_RULES, HeadSignIO

__all__ = [
    "Autos",
    "from_fake_pretrained",
    "hf_faten_rules",
    "hf_fake_mode",
]


def hf_faten_rules() -> RegRuleList[TorchDispThunk, object]:
    """
    `FATEN_RULES`, but a bool `.item()` alternates `True` / `False`,
    s.t. data dependent loops (e.g. `while mask.any(): resample`) exit.
    """

    alt = itertools.cycle([True, False])

    rules: RegRuleList[TorchDispThunk, object] = reg_rule_list()

    # Overwrite the rules.
    # Since the overrides are already handled by the base,
    # register custom rules first so it gets routed there first.
    rules.register_adhoc(_is_bool_item)(lambda _: next(alt))
    for rule in FATEN_RULES:
        rules.append(rule)

    return rules


def _is_bool_item(thunk: TorchDispThunk) -> bool:
    if thunk.func is not torch.ops.aten._local_scalar_dense.default:
        return False

    (x,) = thunk.args
    return x.dtype == torch.bool


@ctxl.contextmanager
def hf_fake_mode() -> cabc.Generator[None]:
    "`route_faten_mode` with `hf_faten_rules`, for models calling data dependent ops (e.g. `.item()` in init)."

    with route_faten_mode(hf_faten_rules()):
        yield


@dcls.dataclass(frozen=True)
class Autos:
    "Strategy for a head's HF auto classes, and the fake modes to build and run it in."

    model: type
    "E.g. `transformers.AutoModelForSequenceClassification`."

    tokenizer: type
    "E.g. `transformers.AutoTokenizer`, `transformers.AutoImageProcessor`."

    fake_mode: cabc.Callable[[], typing.ContextManager] = fake_mode
    "Entered while building the model. Default plain fake mode."

    forward_mode: cabc.Callable[[], typing.ContextManager] = hf_fake_mode
    "Entered while running the model on fake inputs."

    @property
    def sign(self) -> cabc.Callable[[typing.Any], HeadSignIO]:
        "The head's signature, `config -> HeadSignIO`, from `HEAD_RULES`."

        return HEAD_RULES[self.model]


def from_fake_pretrained(name: str, autos: Autos) -> tuple[typing.Any, typing.Any]:
    "`(model, tokenizer)` of checkpoint `name`: real config and tokenizer, model built in fake mode (no weights)."

    config = transformers.AutoConfig.from_pretrained(name)

    with autos.fake_mode():
        model = autos.model.from_config(config)

    tokenizer = autos.tokenizer.from_pretrained(name)
    return model, tokenizer
