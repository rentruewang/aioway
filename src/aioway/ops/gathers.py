# Copyright (c) AIoWay Authors - All Rights Reserved

"`GatherOp`: pull several `Thunk`s at once, session-run style."

from .ops import Op

__all__ = ["GatherOp"]


class GatherOp(Op[tuple]):
    """
    Its args as a tuple. A `TupleTSpec`, any tspec accepted, including `UnitTSpec` (effects).

    Run order does NOT matter: only data dependencies order them, the tuple order is only the output layout.
    Shared deps run once under a caching executor, e.g. `DagOpExec`.
    """

    def forward(self, *xs) -> tuple:
        return xs
