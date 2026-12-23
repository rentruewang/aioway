# Copyright (c) AIoWay Authors - All Rights Reserved

"The tspecs emitters take: sized seqs of float / int items, maybe with a range."

from aioway.t import (
    DTypeFamily,
    DTypeRefine,
    ItemTSpec,
    KindTSpec,
    RangeRefine,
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


def float_list_tspec(length: int, *shape: int) -> SeqTSpec | ItemTSpec:
    "Float examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=float_tensor_tspec())


def float_range_list_tspec(
    low: float, high: float, length: int, *shape: int
) -> SeqTSpec | ItemTSpec:
    "Float examples of shape `[length, *shape]`, values in `[low, high]`."

    return sized_tspec(length, *shape, inner=float_range_tspec(low, high))


def int_range_item_tspec(low: int, high: int) -> ItemTSpec:
    "One int per example, values in `[low, high]`."

    return int_range_tspec(low, high)


def int_list_tspec(length: int, *shape: int) -> SeqTSpec | ItemTSpec:
    "Int examples of shape `[length, *shape]`."

    return sized_tspec(length, *shape, inner=int_tensor_tspec())


def leaf_of(tspec: object, /) -> ItemTSpec | None:
    "The item at the bottom of nested seqs, `None` if there is none."

    while isinstance(tspec, SeqTSpec):
        tspec = tspec.inner

    return tspec if isinstance(tspec, ItemTSpec) else None


def family_of(tspec: object, /) -> DTypeFamily | None:
    "The dtype family of the leaf item, `None` if unknown."

    if (leaf := leaf_of(tspec)) is None:
        return None

    r = leaf.refine.get(DTypeRefine)
    return r.family if r is not None else None


def range_of(tspec: object, /) -> RangeRefine | None:
    "The value range of the leaf item, `None` if unknown."

    if (leaf := leaf_of(tspec)) is None:
        return None

    return leaf.refine.get(RangeRefine)


def shape_of(tspec: TSpec, ndim: int, /) -> Shape | None:
    "The shape per example, `None` if unknown, not exact, or not `ndim` dims."

    kind = tspec.extract(KindTSpec)
    shape = kind.shape_glob.exact_shape if kind is not None else None
    return shape if shape is not None and len(shape) == ndim else None
