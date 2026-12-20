# Copyright (c) AIoWay Authors - All Rights Reserved

"`NetMorphLinearDeeper` on `Thunk` trees instead of `nn.Sequential`."

import dataclasses as dcls
import typing

import torch
from torch import nn

from aioway.ops import ModuleThunk, Thunk

from .rewrites import Rewrite

__all__ = ["NetMorphLinearOpDeeper"]


@dcls.dataclass(frozen=True)
class NetMorphLinearOpDeeper(Rewrite):
    """
    Deepens `Linear -> *middle -> Linear` in a `Thunk` tree into
    `Linear -> *middle -> identity Linear -> *middle -> Linear`.

    Like `NetMorphLinearSeqDeeper`, but on `ModuleThunk`s.
    The `Thunk`s up to the middle are kept, so others depending on them are unchanged.
    """

    middle: tuple[type[nn.Module], ...] = (nn.ReLU,)
    "Types of the modules between the two `nn.Linear`, in order."

    def __call__(self, root: Thunk, /) -> Thunk:
        "`root` with the first chain (in post order) deepened."

        # Right now this is 2 pass, because it's adapted from the old version.
        for op in root.post_order():
            if (chain := self._query(op)) is not None:
                return root.replace({op: self._map(chain)})

        return NotImplemented

    def _query(self, op: Thunk) -> list[ModuleThunk] | None:
        "The chain ending at `op`, innermost first."

        return _TypeChain((nn.Linear, *self.middle, nn.Linear))(op)

    def _map(self, chain: list[ModuleThunk]) -> Thunk:
        "The deeper replacement of the chain's last `Thunk`."

        first, *middle, last = chain
        inserted = identity_init_linear(first.net)

        # Stack the identity and the middles again on the kept part.
        [x] = last.__deps__

        x = _rebase(_with_module(first, inserted), x)
        for op in middle:
            x = _rebase(op, x)
        return _rebase(last, x)


@dcls.dataclass(frozen=True)
class _TypeChain:
    """
    Match a chain of `ModuleThunk`s `a(b(c(...)))`, like `nn.Sequential`.

    Modules are matched with `isinstance`, e.g. `(nn.Linear, nn.ReLU)`.
    Each `Thunk` in the chain must have a single dependency.
    """

    pattern: tuple[type[nn.Module], ...]
    "The module types of the chain, from the innermost (applied first)."

    def __call__(self, end: Thunk, /) -> list[ModuleThunk] | None:
        "The chain ending at `end`, innermost first, `None` if no match."

        reverse_chain: list[ModuleThunk] = []
        op = end

        for typ in reversed(self.pattern):
            if not isinstance(op, ModuleThunk) or not isinstance(op.net, typ):
                return None

            deps = op.__deps__
            if len(deps) != 1:
                return None

            reverse_chain.append(op)
            [op] = deps

        return reverse_chain[::-1]


def _rebase(op: Thunk, dep: Thunk) -> Thunk:
    "`op` with its single dependency replaced by `dep`."
    [old] = op.__deps__
    return op.replace({old: dep})


def _with_module(op: ModuleThunk, module: nn.Module) -> ModuleThunk:
    "`op` with its module replaced by `module`."
    (name,) = [f.name for f in dcls.fields(op) if getattr(op, f.name) is op.net]
    changes: dict[str, typing.Any] = {name: module}
    return dcls.replace(op, **changes)


@torch.no_grad()
def identity_init_linear(layer: nn.Module) -> nn.Linear:
    assert isinstance(layer, nn.Linear)
    out_features = layer.out_features
    linear = nn.Linear(out_features, out_features)

    # In fake mode, these are automatically no-op.
    linear.weight.copy_(torch.eye(out_features))
    linear.bias.zero_()

    return linear
