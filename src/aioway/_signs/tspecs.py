# Copyright (c) AIoWay Authors - All Rights Reserved

"`Sign` annotated with tspecs: the signature of a tspec function."

import functools
import inspect
import typing
from collections import abc as cabc

from aioway.t import TSpec

from .signs import EMPTY, BoundArgs, Param, ParamKind, Sign, check_annots

__all__ = [
    "TSpecParam",
    "TSpecSign",
    "TSpecBoundArgs",
    "tspec_param",
    "tspec_sign",
]


class TSpecParam(Param["TSpec"]):
    "A `Param` annotated with tspecs."

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.annotation], TSpec)

    def __eq__(self, other) -> bool:
        # `inspect` never sees the tspecs, compare them here.
        if isinstance(other, TSpecParam) and self.annotation != other.annotation:
            return False

        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    @functools.cached_property
    def _inspect(self) -> inspect.Parameter:
        "TSpecs are not for `inspect`, no annotation."

        # Drop annotation here, do not rely on `inspect` not checking.
        return inspect.Parameter(
            self.name, self.kind.to_inspect(), default=self.default
        )


class TSpecSign(Sign["TSpec"]):
    "A `Sign` annotated with tspecs."

    PARAM_TYPE = TSpecParam

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.return_annotation], TSpec)

    @functools.cached_property
    def _inspect(self) -> inspect.Signature:
        "TSpecs are not for `inspect`, no return annotation."

        return inspect.Signature([p.strip_type().to_inspect() for p in self.param_list])

    def __eq__(self, other) -> bool:
        # `inspect` never sees the tspecs, compare them here.
        if isinstance(other, TSpecSign):
            if self.args_annot() != other.args_annot():
                return False

            if self.return_annotation != other.return_annotation:
                return False

        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    @classmethod
    @typing.override
    def _bound(cls) -> type[TSpecBoundArgs]:
        return TSpecBoundArgs


class TSpecBoundArgs(BoundArgs["TSpec"]):
    "A `BoundArgs` of a `TSpecSign`."

    SIGN_TYPE = TSpecSign


def tspec_param(
    name: str,
    kind: ParamKind = ParamKind.POSITIONAL_OR_KEYWORD,
    *,
    default: typing.Any = EMPTY,
    annotation: TSpec = EMPTY,
) -> TSpecParam:
    return TSpecParam(name, kind, default=default, annotation=annotation)


def tspec_sign(
    param_list: cabc.Iterable[TSpecParam] = (), *, return_annotation: TSpec = EMPTY
) -> TSpecSign:
    return TSpecSign(tuple(param_list), return_annotation=return_annotation)
