# Copyright (c) AIoWay Authors - All Rights Reserved

"Accessors: each reads 1 contract or tag of a tspec."

import typing

from aioway.t.attrs import DTypeFamily, Shape

from .core import DTypeTSpec, KindTSpec, RangeTSpec, SeqTSpec, TSpec, extract

__all__ = ["Accessor", "leaf_of", "family_of", "range_of", "shape_of"]


@typing.runtime_checkable
class Accessor[T](typing.Protocol):
    "Reads 1 contract or tag of a tspec, `None` if missing."

    def __call__(self, tspec: TSpec, /) -> T | None: ...


def leaf_of(tspec: TSpec, /) -> TSpec:
    "What is at the bottom of nested seqs."

    while (outer := extract(tspec, SeqTSpec)) is not None:
        tspec = outer.inner

    return tspec


def family_of(tspec: TSpec, /) -> DTypeFamily | None:
    "The dtype family of the leaf, `None` if unknown."

    dtype = extract(leaf_of(tspec), DTypeTSpec)
    return dtype.family if dtype is not None else None


def range_of(tspec: TSpec, /) -> RangeTSpec | None:
    "The value range of the leaf, `None` if unknown."

    return extract(leaf_of(tspec), RangeTSpec)


def shape_of(tspec: TSpec, /) -> Shape | None:
    "The shape per example, `None` if unknown or not exact."

    kind = extract(tspec, KindTSpec)
    return kind.shape_glob.exact_shape if kind is not None else None
