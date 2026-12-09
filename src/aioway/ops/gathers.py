# Copyright (c) AIoWay Authors - All Rights Reserved

"`GatherOp`: pull several `Op`s at once, session-run style."

import typing
from collections import abc as cabc

from .domains import AnyDomain, Domain, EffectTupleDomain
from .ops import EffectOp, Op

__all__ = ["GatherOp"]


class GatherOp(EffectOp[tuple]):
    """
    Run `ops`, and return their values as a tuple.

    Run order does NOT matter: only data dependencies order them, the tuple order is only the output layout.
    Any domain is accepted, including `UnitDomain` (effects).
    Shared deps run once under a caching executor, e.g. `DagOpExec`.

    TODO: Considering a new base for it (mixed pure / effect), instead of `EffectOp`.
    """

    ops: tuple[Op, ...]
    "The `Op`s to pull, in order."

    @typing.override
    def __order__(self) -> cabc.Sequence[tuple[Op, Op]]:
        return ()

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [AnyDomain() for _ in self.ops]

    @typing.override
    def _infer_domain(self) -> EffectTupleDomain:
        return EffectTupleDomain(tuple(op.__domain__ for op in self.ops))

    @typing.override
    def execute(self) -> tuple:
        return tuple(op() for op in self.ops)
