# Copyright (c) AIoWay Authors - All Rights Reserved

"Gathers: pull several `Thunk`s at once, session-run style."

import typing

from .ops import Op
from .thunks import Thunk, thunk

__all__ = ["TupleGatherOp", "DictGatherOp", "tuple_gather_thunk", "dict_gather_thunk"]


class TupleGatherOp(Op[tuple]):
    """
    Return the values of the `Thunk`s it is applied on (positional), as a tuple.
    A `TupleTSpec`, pure if all inputs are.

    Run order does NOT matter: only data dependencies order them, the tuple order is only the output layout.
    Any tspec is accepted, including `UnitTSpec` (effects).
    Shared deps run once under a caching executor, e.g. `DagOpExec`.

    Todo:
        Considering a new base for it (mixed pure / effect), for now plain `Op`.
    """

    @typing.override
    def forward(self, *values) -> tuple:
        return values


class DictGatherOp(Op[frozendict]):
    "`TupleGatherOp`, but keyword inputs and a `frozendict` output."

    @typing.override
    def forward(self, **values) -> frozendict:
        return frozendict(values)


# Utilities ====


def tuple_gather_thunk(*ops: Thunk) -> Thunk[tuple]:
    "`ops` gathered as a tuple, as a `Thunk`."
    return thunk(TupleGatherOp(), *ops)


def dict_gather_thunk(**ops: Thunk) -> Thunk[frozendict]:
    "`ops` gathered as a `frozendict`, as a `Thunk`."
    return thunk(DictGatherOp(), **ops)
