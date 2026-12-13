# Copyright (c) AIoWay Authors - All Rights Reserved

"`Sign` annotated with types: the signature of a function."

import typing
from collections import abc as cabc

from .signs import EMPTY, BoundArgs, Param, ParamKind, Sign, check_annots

__all__ = [
    "CallParam",
    "CallSign",
    "CallBoundArgs",
    "call_param",
    "call_sign",
]


class CallParam(Param[type]):
    "A `Param` annotated with types."

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.annotation], domain=False)


class CallSign(Sign[type]):
    "A `Sign` annotated with types."

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.return_annotation], domain=False)

    @classmethod
    @typing.override
    def _param(cls) -> type[CallParam]:
        return CallParam

    @classmethod
    @typing.override
    def _bound(cls) -> type[CallBoundArgs]:
        return CallBoundArgs


class CallBoundArgs(BoundArgs[type]):
    "A `BoundArgs` of a `CallSign`."

    def __post_init__(self) -> None:
        super().__post_init__()

        if not isinstance(self.sign, CallSign):
            raise TypeError(f"Expected `CallSign`, got {type(self.sign)=}.")

    @classmethod
    @typing.override
    def _sign(cls) -> type[CallSign]:
        return CallSign


def call_param(
    name: str,
    kind: ParamKind = ParamKind.POSITIONAL_OR_KEYWORD,
    *,
    default: typing.Any = EMPTY,
    annotation: type = EMPTY,
) -> CallParam:
    return CallParam(name, kind, default=default, annotation=annotation)


def call_sign(
    param_list: cabc.Iterable[CallParam] = (), *, return_annotation: type = EMPTY
) -> CallSign:
    return CallSign(tuple(param_list), return_annotation=return_annotation)
