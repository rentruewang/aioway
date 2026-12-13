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

        return inspect.Signature([p.to_inspect() for p in self.strip_type().param_list])

    @classmethod
    @typing.override
    def _bound(cls) -> type[DomainBoundArgs]:
        return DomainBoundArgs


class DomainBoundArgs(BoundArgs["Domain"]):
    "A `BoundArgs` of a `DomainSign`."

    SIGN_TYPE = DomainSign

    def __post_init__(self) -> None:
        super().__post_init__()

        if not isinstance(self.sign, DomainSign):
            raise TypeError(f"Expected `DomainSign`, got {type(self.sign)=}.")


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
