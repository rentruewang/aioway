# Copyright (c) AIoWay Authors - All Rights Reserved

"`Sign` annotated with domains: the signature of a domain function."

import functools
import inspect
import typing
from collections import abc as cabc

lazy from aioway.ops import Domain

from .signs import EMPTY, BoundArgs, Param, ParamKind, Sign, check_annots

__all__ = [
    "DomainParam",
    "DomainSign",
    "DomainBoundArgs",
    "domain_param",
    "domain_sign",
]


class DomainParam(Param["Domain"]):
    "A `Param` annotated with domains."

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.annotation], Domain)

    def __eq__(self, other) -> bool:
        # `inspect` never sees the domains, compare them here.
        if isinstance(other, DomainParam) and self.annotation != other.annotation:
            return False

        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    @functools.cached_property
    def _inspect(self) -> inspect.Parameter:
        "Domains are not for `inspect`, no annotation."

        # Drop annotation here, do not rely on `inspect` not checking.
        return inspect.Parameter(
            self.name, self.kind.to_inspect(), default=self.default
        )


class DomainSign(Sign["Domain"]):
    "A `Sign` annotated with domains."

    PARAM_TYPE = DomainParam

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.return_annotation], Domain)

    @functools.cached_property
    def _inspect(self) -> inspect.Signature:
        "Domains are not for `inspect`, no return annotation."

        return inspect.Signature([p.strip_type().to_inspect() for p in self.param_list])

    def __eq__(self, other) -> bool:
        # `inspect` never sees the domains, compare them here.
        if isinstance(other, DomainSign):
            if self.args_annot() != other.args_annot():
                return False

            if self.return_annotation != other.return_annotation:
                return False

        return super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    @classmethod
    @typing.override
    def _bound(cls) -> type[DomainBoundArgs]:
        return DomainBoundArgs


class DomainBoundArgs(BoundArgs["Domain"]):
    "A `BoundArgs` of a `DomainSign`."

    SIGN_TYPE = DomainSign


def domain_param(
    name: str,
    kind: ParamKind = ParamKind.POSITIONAL_OR_KEYWORD,
    *,
    default: typing.Any = EMPTY,
    annotation: Domain = EMPTY,
) -> DomainParam:
    return DomainParam(name, kind, default=default, annotation=annotation)


def domain_sign(
    param_list: cabc.Iterable[DomainParam] = (), *, return_annotation: Domain = EMPTY
) -> DomainSign:
    return DomainSign(tuple(param_list), return_annotation=return_annotation)
