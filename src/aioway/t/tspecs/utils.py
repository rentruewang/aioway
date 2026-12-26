# Copyright (c) AIoWay Authors - All Rights Reserved

"Generic utilities to build tspecs. Outside `aioway.t.tspecs`, build tspecs with these (also `audio`, `vision`, `text`, `probs`)."

from collections import abc as cabc

import tensordict as td
import torch

from aioway.t.attrs import DType, DTypeLike

from .collections import DictTSpec, TupleTSpec
from .items import DTypeTSpec, LowerTSpec, TDictTSpec, TensorTSpec, UpperTSpec
from .logics import AndTSpec, NotTSpec, OrTSpec, extract
from .seqs import AxesTSpec, AxisOrdering, ShapeTSpec
from .tspecs import TSpec

__all__ = [
    "Pair",
    "tensor_tspec",
    "dtype_tspec",
    "float_tensor_tspec",
    "int_tensor_tspec",
    "range_tspec",
    "int_range_tspec",
    "float_range_tspec",
    "tdict_tspec",
    "dict_tspec",
    "tuple_tspec",
    "pair_tspec",
    "sized_tspec",
    "padded_set_tspec",
]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    "What the model sees."

    target: torch.Tensor
    "What the model should predict from `input`."


# Items ====


def tensor_tspec() -> TensorTSpec:
    "Any tensor."

    return TensorTSpec()


def dtype_tspec(dtype: DTypeLike, /) -> DTypeTSpec:
    "The family of `dtype`, e.g. `torch.float32` is `float`."

    return DTypeTSpec(DType.parse(dtype).family)


def float_tensor_tspec() -> TSpec:
    "A float tensor."

    return TensorTSpec() & DTypeTSpec("float")


def int_tensor_tspec() -> TSpec:
    "An int tensor."

    return TensorTSpec() & DTypeTSpec("int")


def range_tspec(low: float, high: float) -> TSpec:
    "Values in `[low, high]`, of any dtype."

    return LowerTSpec(low) & UpperTSpec(high)


def int_range_tspec(low: int, high: int) -> TSpec:
    "An int tensor, values in `[low, high]`, e.g. a class id."

    return int_tensor_tspec() & range_tspec(low, high)


def float_range_tspec(low: float, high: float) -> TSpec:
    "A float tensor, values in `[low, high]`, e.g. pixels."

    return float_tensor_tspec() & range_tspec(low, high)


def tdict_tspec(fields: cabc.Mapping[str, TSpec], /) -> TDictTSpec:
    "A tensordict with these fields, other fields allowed."

    return TDictTSpec.from_mapping(fields)


def dict_tspec(
    fields: cabc.Mapping[str, TSpec],
    /,
    optional: cabc.Mapping[str, TSpec] = frozendict(),
) -> DictTSpec:
    "A (loose) mapping with these keys, `optional` ones checked if present. Not homogeneous, see `tdict_tspec`."

    return DictTSpec(frozendict(fields), frozendict(optional))


def tuple_tspec(*tspecs: TSpec) -> TupleTSpec:
    "A plain (loose) tuple, one tspec per item."

    return TupleTSpec(tspecs)


def pair_tspec(input: TSpec, target: TSpec) -> TDictTSpec:
    "A `Pair`'s fields: `input` and `target` in these tspecs."

    return tdict_tspec({"input": input, "target": target})


# Seqs ====


def seq(
    inner: TSpec, ordering: AxisOrdering = AxisOrdering.PLAIN, length: int = -1
) -> TSpec:
    "A list of `inner`: 1 more dim in front of the ones it has."

    parts = inner.tspecs if isinstance(inner, AndTSpec) else (inner,)

    # Right now we don't handle multiple possible shapes for simplcity.
    assert not any(
        isinstance(part, OrTSpec | NotTSpec) for part in parts
    ), f"Use `seq(a) | seq(b)`, not `seq(a | b)`, got {inner}."

    shape = extract(inner, ShapeTSpec)
    axes = extract(inner, AxesTSpec)
    dims = shape.dims if shape is not None else ()
    orderings = axes.orderings if axes is not None else ()

    return AndTSpec(
        (
            *(p for p in parts if not isinstance(p, ShapeTSpec | AxesTSpec)),
            ShapeTSpec((length, *dims)),
            AxesTSpec((ordering, *orderings)),
        )
    )


def sized_tspec(*shape: int, inner: TSpec = TensorTSpec()) -> TSpec:
    "A list of `inner`, `shape` in front of its dims."

    tspec = inner

    for length in reversed(shape):
        tspec = seq(tspec, length=length)

    return tspec


def padded_set_tspec(inner: TSpec, size: int = -1) -> TSpec:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    return seq(inner, length=size)
