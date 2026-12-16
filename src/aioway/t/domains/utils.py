# Copyright (c) AIoWay Authors - All Rights Reserved

"Generic utilities to build domains. Outside `aioway.t.domains`, build domains with these (also `audio`, `vision`, `text`, `probs`)."

import dataclasses as dcls
import typing
from collections import abc as cabc

import tensordict as td
import torch

from .core import (
    AxisOrdering,
    DictDomain,
    Domain,
    DTypeRefine,
    Fields,
    ItemDomain,
    LengthRefine,
    RangeRefine,
    Refines,
    SeqDomain,
    SetDomain,
    TDictDomain,
    TupleDomain,
)

__all__ = [
    "Pair",
    "tensor_domain",
    "float_tensor_domain",
    "int_tensor_domain",
    "int_range_domain",
    "float_range_domain",
    "tdict_domain",
    "dict_domain",
    "tuple_domain",
    "pair_domain",
    "sized_domain",
    "padded_set_domain",
    "strip_refine",
]


class Pair(td.TensorClass):
    "An input and its target: what a split gives."

    input: torch.Tensor
    "What the model sees."

    target: torch.Tensor
    "What the model should predict from `input`."


# Items ====


def tensor_domain() -> ItemDomain:
    "Any tensor."

    return ItemDomain()


def float_tensor_domain() -> ItemDomain:
    "A float tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="float")))


def int_tensor_domain() -> ItemDomain:
    "An int tensor."

    return ItemDomain(refine=Refines.of(DTypeRefine(family="int")))


def int_range_domain(low: int, high: int) -> ItemDomain:
    "An int tensor, values in `[low, high]`, e.g. a class id."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=low, high=high))
    )


def float_range_domain(low: float, high: float) -> ItemDomain:
    "A float tensor, values in `[low, high]`, e.g. pixels."

    return ItemDomain(
        refine=Refines.of(DTypeRefine(family="float"), RangeRefine(low=low, high=high))
    )


def tdict_domain(fields: cabc.Mapping[str, Domain], /) -> TDictDomain:
    "A tensordict with these fields, other fields allowed."

    return TDictDomain.from_mapping(fields)


def dict_domain(
    fields: cabc.Mapping[str, Domain],
    /,
    optional: cabc.Mapping[str, Domain] = frozendict(),
) -> DictDomain:
    "A (loose) mapping with these keys, `optional` ones checked if present. Not homogeneous, see `tdict_domain`."

    return DictDomain(frozendict(fields), frozendict(optional))


def tuple_domain(*domains: Domain) -> TupleDomain:
    "A plain (loose) tuple, one domain per item."

    return TupleDomain(domains)


def pair_domain(input: Domain, target: Domain) -> TDictDomain:
    "A `Pair`'s fields: `input` and `target` in these domains."

    return tdict_domain({"input": input, "target": target})


# Seqs ====


def seq(
    inner: Domain, ordering: AxisOrdering = AxisOrdering.PLAIN, length: int = -1
) -> SeqDomain:
    refine = Refines.of(LengthRefine(length=length)) if length != -1 else Refines()
    return SeqDomain(inner, ordering=ordering, refine=refine)


def sized_domain(
    *shape: int, inner: ItemDomain = ItemDomain()
) -> SeqDomain | ItemDomain:
    "Nested sized seqs of `shape`, ending with the item `inner`."

    domain: SeqDomain | ItemDomain = inner

    for length in reversed(shape):
        domain = seq(domain, length=length)

    return domain


def padded_set_domain(inner: Domain, size: int = -1) -> SetDomain:
    """
    An unordered set padded to `size`, `[size, ...]`, e.g. detection queries.

    Empty slots are marked by the producer, e.g. a "no object" class.
    """

    refine = Refines.of(LengthRefine(length=size)) if size != -1 else Refines()
    return SetDomain(inner, refine=refine)


def strip_refine(val: typing.Any, /) -> typing.Any:
    """
    Without `Refines` at any level, only the structure is left.

    Since core domains should rarely change (refines change more),
    and that this function strips the refinements, using `match` is ok.
    """

    match val:
        case Refines():
            return Refines()
        case Domain():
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
