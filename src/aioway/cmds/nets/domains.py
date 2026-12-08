# Copyright (c) AIoWay Authors - All Rights Reserved

"The domains emitters take: sized seqs of float / int items, maybe with a range."

from aioway.ops import (
    DTypeRefine,
    ItemDomain,
    RangeRefine,
    SeqDomain,
    float_range_domain,
    float_tensor_domain,
    int_range_domain,
    int_tensor_domain,
    sized_domain,
)
from aioway.t import DTypeFamily

__all__ = [
    "float_list_domain",
    "float_range_list_domain",
    "int_range_item_domain",
    "int_list_domain",
    "leaf_of",
    "family_of",
    "range_of",
]


def float_list_domain(length: int, *shape: int) -> SeqDomain | ItemDomain:
    "Float examples of shape `[length, *shape]`."

    return sized_domain(length, *shape, inner=float_tensor_domain())


def float_range_list_domain(
    low: float, high: float, length: int, *shape: int
) -> SeqDomain | ItemDomain:
    "Float examples of shape `[length, *shape]`, values in `[low, high]`."

    return sized_domain(length, *shape, inner=float_range_domain(low, high))


def int_range_item_domain(low: int, high: int) -> ItemDomain:
    "One int per example, values in `[low, high]`."

    return int_range_domain(low, high)


def int_list_domain(length: int, *shape: int) -> SeqDomain | ItemDomain:
    "Int examples of shape `[length, *shape]`."

    return sized_domain(length, *shape, inner=int_tensor_domain())


def leaf_of(domain: object, /) -> ItemDomain | None:
    "The item at the bottom of nested seqs, `None` if there is none."

    while isinstance(domain, SeqDomain):
        domain = domain.inner

    return domain if isinstance(domain, ItemDomain) else None


def family_of(domain: object, /) -> DTypeFamily | None:
    "The dtype family of the leaf item, `None` if unknown."

    if (leaf := leaf_of(domain)) is None:
        return None

    r = leaf.refine.get(DTypeRefine)
    return r.family if r is not None else None


def range_of(domain: object, /) -> RangeRefine | None:
    "The value range of the leaf item, `None` if unknown."

    if (leaf := leaf_of(domain)) is None:
        return None

    return leaf.refine.get(RangeRefine)
