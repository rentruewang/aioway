# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The set family: unordered `inner[length]`, no uniqueness promised.
A `TSet` (items on their own), or padded (list dim at `-ndim`, empty slots marked by the producer).
"""

from aioway.t.cols import TSet

from .seqs import ListKindTSpec

__all__ = ["SetTSpec"]


class SetTSpec(ListKindTSpec):
    "Unordered `inner[length]`. No ordering."

    def __str__(self) -> str:
        return f"Set[{self.inner}, {self.length}]"

    def is_in(self, obj, /) -> bool:
        if not isinstance(obj, TSet):
            return super().is_in(obj)

        return self._length_ok(len(obj)) and all(self.inner.is_in(item) for item in obj)
