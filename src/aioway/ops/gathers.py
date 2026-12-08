# Copyright (c) AIoWay Authors - All Rights Reserved

"`GatherOp`: pull several `Op`s at once, session-run style."

import typing
from collections import abc as cabc

from .domains import AnyDomain, Domain, PureDomain, StepsDomain, TupleDomain
from .ops import ExprOp, Op

__all__ = ["GatherOp"]


class GatherOp(ExprOp[tuple]):
    """
    Run `ops` in order, and return their values as a tuple.

    Any domain is accepted, including `UnitDomain` (effects).
    Shared deps run once under a caching executor, e.g. `DagOpExec`.
    """

    ops: tuple[Op, ...]
    "The `Op`s to pull, in order."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return [AnyDomain() for _ in self.ops]

    @typing.override
    def _infer_domain(self) -> TupleDomain | StepsDomain:
        domains = tuple(op.__domain__ for op in self.ops)
        pures = tuple(d for d in domains if isinstance(d, PureDomain))
        if len(pures) == len(domains):
            return TupleDomain(pures)
        else:
            return StepsDomain(domains)

    @typing.override
    def execute(self) -> tuple:
        return tuple(op() for op in self.ops)
