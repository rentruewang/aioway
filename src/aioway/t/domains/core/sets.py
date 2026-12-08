# Copyright (c) AIoWay Authors - All Rights Reserved

"""
The set family: unordered `inner[length]`, no uniqueness promised.
A `TSet` (items on their own), or padded (list dim at `-ndim`, empty slots marked by the producer).
"""

from aioway.t.cols import TSet

from .seqs import ListKindDomain

__all__ = ["SetDomain"]


class SetDomain(ListKindDomain):
    "Unordered `inner[length]`. No ordering."

    def __str__(self) -> str:
        return f"Set[{self.inner}, {self.length}]"

    def check_type(self, obj, /) -> None:
        if not isinstance(obj, TSet):
            return super().check_type(obj)

        self._check_length(len(obj))
        for item in obj:
            self.inner.check_type(item)

    def check_data(self, obj, /) -> None:
        if not isinstance(obj, TSet):
            return super().check_data(obj)

        for item in obj:
            self.inner.check_data(item)
