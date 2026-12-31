# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfFwdOp`: HF `forward` on a dict of kwargs."

import inspect
import typing

import tensordict as td
import torch
import transformers as T
from torch import nn

from aioway._pytrees.compat import register_pytree_node
from aioway._signs import TSpecSign, tspec_param, tspec_sign
from aioway.ops.ops import Op, OpTSpecMismatch
from aioway.ops.thunks import Thunk, thunk
from aioway.t import TSpec

from .rules import HEAD_RULES, HeadSignIO

__all__ = ["HfFwdOp", "hf_fwd_thunk"]


def _register_dict(cls: typing.Any) -> None:
    "Register an HF dict-like (`BatchEncoding`, `BatchFeature`) as a pytree, s.t. it's a tensor container."

    register_pytree_node(
        cls,
        flatten_fn=lambda d: (list(d.values()), list(d.keys())),
        unflatten_fn=lambda values, keys: cls(dict(zip(keys, values))),
    )


_register_dict(T.BatchEncoding)
_register_dict(T.BatchFeature)


class HfFwdOp(Op):
    """
    An HF head's `forward` on `x`, a dict of `forward` kwargs (e.g. a tokenizer's `BatchEncoding`).
    Keys `forward` doesn't take are dropped. Contract from `HEAD_RULES[head]`.

    `model` is the huggingface module, `head` the `AutoModelFor*` class, e.g. from `Autos.model`.
    """

    def __init__(self, model: nn.Module, head: type) -> None:
        super().__init__()
        self.model = model
        self.head = head

    @property
    @typing.override
    def __tspec_sign__(self) -> TSpecSign:
        if self.head not in HEAD_RULES:
            return NotImplemented

        return hf_sign(self.sig.input, self.sig.output)

    @property
    def sig(self) -> HeadSignIO:
        if (rule := HEAD_RULES.get(self.head)) is None:
            raise OpTSpecMismatch(f"{self.head.__name__} has no signature yet")

        return rule(self.model.config)

    @typing.override
    def forward(self, x) -> td.TensorDict | torch.Tensor:
        # Skip using `.bind` because it checks the argument.
        # Basically this allows missing keys. `x` unpacked here.
        params = inspect.signature(self.model.forward).parameters
        out = self.model(**{k: v for k, v in x.items() if k in params})

        # A bare tensor `forward` (e.g. Decision): its output tspec is a tensor tspec.
        if isinstance(out, torch.Tensor):
            return out

        # The dict compatible output, prevalent in HF.
        level, st = self.sig.inner_most_tspec_level()
        fields = {k: out[k] for k in st.fields}
        first = next(iter(fields.values()))
        return td.TensorDict(fields, batch_size=first.shape[: 1 + level])


# Utilities ====


def hf_sign(x: TSpec, returns: TSpec) -> TSpecSign:
    "`(x: x) -> returns`, the signature of HF ops."
    return tspec_sign([tspec_param("x", annotation=x)], return_annotation=returns)


def hf_fwd_thunk(x: Thunk, *, model: nn.Module, head: type) -> Thunk:
    "The `head`'s `forward` on `x`, as a `Thunk`."
    return thunk(HfFwdOp(model, head), x)
