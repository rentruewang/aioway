# Copyright (c) AIoWay Authors - All Rights Reserved

"Generic utilities to build tspecs. Outside `aioway.t.tspecs`, build tspecs with these (also `audio`, `vision`, `text`, `probs`)."

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from .core import (
    AxisOrdering,
    DictTSpec,
    TSpec,
    DTypeRefine,
    Fields,
    ItemTSpec,
    LengthRefine,
    RangeRefine,
    Refines,
    SeqTSpec,
    SetTSpec,
    TDictTSpec,
    TupleTSpec,
)

__all__ = [
    "Pair",
    "tensor_tspec",
    "float_tensor_tspec",
    "int_tensor_tspec",
    "int_range_tspec",
    "float_range_tspec",
    "tdict_tspec",
    "dict_tspec",
    "tuple_tspec",
    "pair_tspec",
    "sized_tspec",
    "padded_set_tspec",
    "strip_refine",
]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    "What the model sees."

    target: torch.Tensor
    "What the model should predict from `input`."


# Items ====


def tensor_tspec() -> ItemTSpec:
    "Any tensor."

    return ItemTSpec()


def float_tensor_tspec() -> ItemTSpec:
    "A float tensor."

    return ItemTSpec(refine=Refines.of(DTypeRefine(family="float")))


def int_tensor_tspec() -> ItemTSpec:
    "An int tensor."

    return ItemTSpec(refine=Refines.of(DTypeRefine(family="int")))


def int_range_tspec(low: int, high: int) -> ItemTSpec:
    "An int tensor, values in `[low, high]`, e.g. a class id."

    return ItemTSpec(
        refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=low, high=high))
    )


def float_range_tspec(low: float, high: float) -> ItemTSpec:
    "A float tensor, values in `[low, high]`, e.g. pixels."

    return ItemTSpec(
        refine=Refines.of(DTypeRefine(family="float"), RangeRefine(low=low, high=high))
    )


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
) -> SeqTSpec:
    refine = Refines.of(LengthRefine(length=length)) if length != -1 else Refines()
    return SeqTSpec(inner, ordering=ordering, refine=refine)


def sized_tspec(
    *shape: int, inner: ItemTSpec = ItemTSpec()
) -> SeqTSpec | ItemTSpec:
    "Nested sized seqs of `shape`, ending with the item `inner`."

    tspec: SeqTSpec | ItemTSpec = inner

    for length in reversed(shape):
        tspec = seq(tspec, length=length)

    return tspec


def padded_set_tspec(inner: TSpec, size: int = -1) -> SetTSpec:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    refine = Refines.of(LengthRefine(length=size)) if size != -1 else Refines()
    return SetTSpec(inner, refine=refine)


def strip_refine(val: typing.Any, /) -> typing.Any:
    """
    Without `Refines` at any level, only the structure is left.

    Since core tspecs should rarely change (refines change more),
    and that this function strips the refinements, using `match` is ok.
    """

    match val:
        case Refines():
            return Refines()
        case TSpec():
            fields = {
                f.name: strip_refine(getattr(val, f.name))
                for f in dcls.fields(val)
                if f.init
            }
            return dcls.replace(val, **fields)
        case Fields():
            return Fields(strip_refine(val.items))
        case tuple():
            return tuple(strip_refine(v) for v in val)
        case frozendict():
            return frozendict({k: strip_refine(v) for k, v in val.items()})
        case _:
            return val
