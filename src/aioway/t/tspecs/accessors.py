# Copyright (c) AIoWay Authors - All Rights Reserved

"Accessors: each reads 1 contract or tag of a tspec."

import typing
from collections import abc as cabc

from aioway.t.attrs import DTypeFamily, Shape, ShapeGlob

from .collections import DictTSpec
from .items import DTypeTSpec, FieldsTSpec, LowerTSpec, TensorTSpec, UpperTSpec
from .logics import OrTSpec, cnf, extract
from .seqs import AxesTSpec, AxisOrdering, ShapeTSpec
from .tspecs import TSpec

__all__ = [
    "Accessor",
    "family_of",
    "lower_of",
    "upper_of",
    "range_of",
    "shape_of",
    "ndim_of",
    "axes_of",
    "fields_of",
    "optional_of",
]


@typing.runtime_checkable
class Accessor[T](typing.Protocol):
    "Reads 1 contract or tag of a tspec, `None` if missing."

    def __call__(self, tspec: TSpec, /) -> T | None: ...


def family_of(tspec: TSpec, /) -> DTypeFamily | None:
    "The dtype family, `None` if unknown."

    dtype = extract(tspec, DTypeTSpec)
    return dtype.family if dtype is not None else None


def lower_of(tspec: TSpec, /) -> float | None:
    "The lowest value, `None` if unknown."

    lower = extract(tspec, LowerTSpec)
    return lower.low if lower is not None else None


def upper_of(tspec: TSpec, /) -> float | None:
    "The highest value, `None` if unknown."

    upper = extract(tspec, UpperTSpec)
    return upper.high if upper is not None else None


def range_of(tspec: TSpec, /) -> tuple[float, float] | None:
    "The `(low, high)`, `None` if either is unknown."

    low = lower_of(tspec)
    high = upper_of(tspec)
    return None if low is None or high is None else (low, high)


def shape_of(tspec: TSpec, /) -> Shape | None:
    "The shape per example, `()` if a tensor has no list dims, `None` if unknown or not exact."

    if (shape := extract(tspec, ShapeTSpec)) is not None:
        return ShapeGlob(shape.dims).exact_shape

    if extract(tspec, TensorTSpec) is None or _shapes_differ(tspec):
        return None

    return Shape.parse()


def ndim_of(tspec: TSpec, /) -> int:
    "The number of list dims, also if their lengths are unknown."

    shape = extract(tspec, ShapeTSpec)
    return len(shape.dims) if shape is not None else 0


def axes_of(tspec: TSpec, /) -> tuple[AxisOrdering, ...] | None:
    "The ordering of each list dim, `None` if unknown."

    axes = extract(tspec, AxesTSpec)
    return axes.orderings if axes is not None else None


def fields_of(tspec: TSpec, /) -> cabc.Mapping[str, TSpec] | None:
    "The tspec of each (required) field, `None` if it has no fields."

    if (tcol := extract(tspec, FieldsTSpec)) is not None:
        return tcol.fields

    mapping = extract(tspec, DictTSpec)
    return mapping.fields if mapping is not None else None


def optional_of(tspec: TSpec, /) -> cabc.Mapping[str, TSpec] | None:
    "The tspec of each optional field, `None` if it can't have any."

    mapping = extract(tspec, DictTSpec)
    return mapping.optional if mapping is not None else None


def _shapes_differ(tspec: TSpec, /) -> bool:
    "If the sides of an `|` have different shapes, e.g. `image | vec`."

    return any(
        isinstance(part, ShapeTSpec)
        for either in cnf(tspec)
        if isinstance(either, OrTSpec)
        for part in either.tspecs
    )
