# Copyright (c) AIoWay Authors - All Rights Reserved

"A `TSet`: unordered items on their own, no uniqueness promised."

from aioway.t.cols import TSet

from .tspecs import AnyTSpec, TSpec

__all__ = ["SetTSpec"]


class SetTSpec(TSpec[TSet]):
    "A `TSet` of `length` items, each in `inner`."

    inner: TSpec = AnyTSpec()
    "The tspec of each item. `AnyTSpec` = any item."

    length: int = -1
    "`-1` if any."

    def __str__(self) -> str:
        return f"Set[{self.inner}, {self.length}]"

    def is_in(self, obj: TSet, /) -> bool:
        return (
            True
            and isinstance(obj, TSet)
            and self.length in (-1, len(obj))
            and all(self.inner.is_in(item) for item in obj)
        )
