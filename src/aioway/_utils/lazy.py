# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import itertools
import typing
from collections import abc as cabc

__all__ = ["LazyKey"]


_END = sentinel("end")
"Fills the shorter `LazyKey` in `==`."


@dcls.dataclass(eq=False, slots=True)
class LazyKey[T = typing.Any]:
    "Wraps an iterator, cached, with lazy element-wise `==` (stops at the first mismatch)."

    it: cabc.Iterator[T]

    seen: list[T] = dcls.field(default_factory=list)

    def __iter__(self) -> cabc.Iterator[T]:
        for i in itertools.count():
            if i == len(self.seen):
                try:
                    self.seen.append(next(self.it))
                except StopIteration:
                    return
            yield self.seen[i]

    def __eq__(self, other) -> bool:
        if not isinstance(other, LazyKey):
            return NotImplemented

        pairs = itertools.zip_longest(self, other, fillvalue=_END)
        return all(s == o for s, o in pairs)

    def __hash__(self) -> int:
        return hash(tuple(self))
