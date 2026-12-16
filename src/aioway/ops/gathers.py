# Copyright (c) AIoWay Authors - All Rights Reserved

"`GatherOp`: pull several `Op`s at once, session-run style."

import typing
from collections import abc as cabc

from aioway.t import AnyDomain, Domain, TupleDomain

from .ops import Op

__all__ = ["GatherOp"]


class GatherOp(Op[tuple]):
    """
    Run `ops`, and return their values as a tuple.
    A `TupleDomain`, pure if all `ops` are.

    Run order does NOT matter: only data dependencies order them, the tuple order is only the output layout.
    Any domain is accepted, including `UnitDomain` (effects).
    Shared deps run once under a caching executor, e.g. `DagOpExec`.

    Todo:
        Considering a new base for it (mixed pure / effect), for now plain `Op`.
    """

    ops: tuple[Op, ...]
    "The `Op`s to pull, in order."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [AnyDomain() for _ in self.ops]

    @typing.override
    def _infer_domain(self) -> TupleDomain:
        return TupleDomain(tuple(op.__domain__ for op in self.ops))

    @typing.override
    def execute(self) -> tuple:
        return tuple(op() for op in self.ops)
