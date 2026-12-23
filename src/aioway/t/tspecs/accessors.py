# Copyright (c) AIoWay Authors - All Rights Reserved

"Accessors: each reads 1 fact of a tspec."

import typing

from aioway.t.attrs import DTypeFamily, Shape

from .core import DTypeTSpec, KindTSpec, RangeTSpec, SeqTSpec, TSpec

__all__ = ["Accessor", "leaf_of", "family_of", "range_of", "shape_of"]


@typing.runtime_checkable
class Accessor[T](typing.Protocol):
    "Reads 1 fact of a tspec."

    def __call__(self, tspec: TSpec, /) -> T: ...


def leaf_of(tspec: TSpec, /) -> TSpec:
    "What is at the bottom of nested seqs."

    while (outer := tspec.extract(SeqTSpec)) is not None:
        tspec = outer.inner

    return tspec


def family_of(tspec: TSpec, /) -> DTypeFamily | None:
    "The dtype family of the leaf, `None` if unknown."

    dtype = leaf_of(tspec).extract(DTypeTSpec)
    return dtype.family if dtype is not None else None


def range_of(tspec: TSpec, /) -> RangeTSpec | None:
    "The value range of the leaf, `None` if unknown."

    return leaf_of(tspec).extract(RangeTSpec)


def shape_of(tspec: TSpec, ndim: int, /) -> Shape | None:
    "The shape per example, `None` if unknown, not exact, or not `ndim` dims."

    kind = tspec.extract(KindTSpec)
    shape = kind.shape_glob.exact_shape if kind is not None else None
    return shape if shape is not None and len(shape) == ndim else None
