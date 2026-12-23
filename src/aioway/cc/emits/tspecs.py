# Copyright (c) AIoWay Authors - All Rights Reserved

"The tspecs emitters take: sized seqs of float / int items, maybe with a range."

from aioway.t import (
    DTypeFamily,
    DTypeTSpec,
    KindTSpec,
    RangeTSpec,
    SeqTSpec,
    Shape,
    TSpec,
    float_range_tspec,
    float_tensor_tspec,
    int_range_tspec,
    int_tensor_tspec,
    sized_tspec,
)

__all__ = [
    "float_list_tspec",
    "float_range_list_tspec",
    "int_range_item_tspec",
    "int_list_tspec",
    "leaf_of",
    "family_of",
    "range_of",
    "shape_of",
]


def float_list_tspec(length: int, *shape: int) -> TSpec:
    "Float examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=float_tensor_tspec())


def float_range_list_tspec(low: float, high: float, length: int, *shape: int) -> TSpec:
    "Float examples of shape `[length, *shape]`, values in `[low, high]`."

    return sized_tspec(length, *shape, inner=float_range_tspec(low, high))


def int_range_item_tspec(low: int, high: int) -> TSpec:
    "One int per example, values in `[low, high]`."

    return int_range_tspec(low, high)


def int_list_tspec(length: int, *shape: int) -> TSpec:
    "Int examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=int_tensor_tspec())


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
