# Copyright (c) AIoWay Authors - All Rights Reserved

"`HfFwdOp`: HF `forward` on a dict of kwargs."

import dataclasses as dcls
import inspect
import typing
from collections import abc as cabc

import tensordict as td
import torch
import transformers as T
from torch import nn

from aioway._pytrees.compat import register_pytree_node
from aioway.ops.domains import Domain
from aioway.ops.ops import Op, OpDomainMismatch

from .rules import HEAD_RULES, HeadSignIO

__all__ = ["HfFwdOp"]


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
    """

    x: Op
    "The input e.g. BatchEncoding as an object not unpacked signautre."

    model: nn.Module = dcls.field(kw_only=True)
    "The huggingface module."

    head: type = dcls.field(kw_only=True)
    "The `AutoModelFor*` class, e.g. from `Autos.model`."

    @property
    def sig(self) -> HeadSignIO:
        if (rule := HEAD_RULES.get(self.head)) is None:
            raise OpDomainMismatch(f"{self.head.__name__} has no signature yet")

        return rule(self.model.config)

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [self.sig.input]

    @typing.override
    def _infer_domain(self) -> Domain:
        return self.sig.output

    @typing.override
    def execute(self) -> td.TensorDict | torch.Tensor:
        # Skip using `.bind` because it checks the argument.
        # Basically this allows missing keys. `x` unpacked here.
        params = inspect.signature(self.model.forward).parameters
        out = self.model(**{k: v for k, v in self.x().items() if k in params})

        # A bare tensor `forward` (e.g. Decision): its output domain is a tensor domain.
        if isinstance(out, torch.Tensor):
            return out

        # The dict compatible output, prevalent in HF.
        level, st = self.sig.inner_most_domain_level()
        fields = {k: out[k] for k in st.fields.items}
        first = next(iter(fields.values()))
        return td.TensorDict(fields, batch_size=first.shape[: 1 + level])
