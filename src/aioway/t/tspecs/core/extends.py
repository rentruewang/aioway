# Copyright (c) AIoWay Authors - All Rights Reserved

"Tspec field values: `Fields`, `TypeReq`."

import dataclasses as dcls
import typing

__all__ = [
    "Fields",
    "TypeReq",
]


@dcls.dataclass(frozen=True)
class TypeReq:
    "A Python class as a tspec field."

    cls: type


@dcls.dataclass(frozen=True)
class Fields:
    """
    Named fields, each a `TSpec`.

    This is needed because some types do not know the fields statically.
    """

    items: frozendict[str, typing.Any] = frozendict()
