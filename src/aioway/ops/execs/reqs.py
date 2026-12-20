# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import typing

from aioway.ops.ops import Thunk, check_sub
from aioway.t import TSpec
from aioway.t.faten import RouteFatenMode

__all__ = ["TSpecReqs"]


@dcls.dataclass(frozen=True)
class TSpecReqs:
    "Producer -> what its consumers require of it, where only a run time check can tell."

    reqs: dict[Thunk, list[TSpec]] = dcls.field(default_factory=dict)
    "The requirements of each producer `Thunk`."

    def __bool__(self) -> bool:
        return bool(self.reqs)

    @classmethod
    def collect(cls, root: Thunk) -> typing.Self:
        "Collect the requirements of every producer under `root`."

        reqs: dict[Thunk, list[TSpec]] = {}
        seen_consumers: set[Thunk] = set()

        for consumer in root.post_order():
            # Shared `Thunk`s are yielded once per consumer.
            if consumer in seen_consumers:
                continue

            # If built in strict mode: every dep is a sub tspec,
            # so the value is already checked by self, no need to check again by req.
            if consumer.__strict_tspec__:
                continue

            seen_consumers.add(consumer)

            for producer, req in zip(consumer.__deps__, consumer.__required_tspecs__):
                # When in loose mode, if the output tspec is already a sub type of requirement,
                # no need to perform checks (because it would also satisfy strict mode).
                if check_sub(producer.__tspec__, req, strict=False):
                    continue

                if producer not in reqs:
                    reqs[producer] = []

                reqs[producer].append(req)

        return cls(reqs)

    def check_result(self, op: Thunk, result) -> None:
        "Check `result` of `op` against its tspec, and what its consumers require of it."

        # Results may be fake: value checks need `RouteFatenMode`.
        with RouteFatenMode().activate():
            op.__tspec__.assert_is_in(result)

            for req in self.reqs.get(op, []):
                req.assert_is_in(result)
