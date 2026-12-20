# Copyright (c) AIoWay Authors - All Rights Reserved

"`GatherThunk`: pull several `Thunk`s at once, session-run style."

import typing

from .ops import Thunk

__all__ = ["GatherThunk"]


class GatherThunk(Thunk[tuple]):
    """
    Run `ops`, and return their values as a tuple.
    A `TupleTSpec`, pure if all `ops` are.

    Run order does NOT matter: only data dependencies order them, the tuple order is only the output layout.
    Any tspec is accepted, including `UnitTSpec` (effects).
    Shared deps run once under a caching executor, e.g. `DagOpExec`.

    Todo:
        Considering a new base for it (mixed pure / effect), for now plain `Thunk`.
    """

    ops: tuple[Thunk, ...]
    "The `Thunk`s to pull, in order."

    @typing.override
    def execute(self) -> tuple:
        return tuple(op() for op in self.ops)
