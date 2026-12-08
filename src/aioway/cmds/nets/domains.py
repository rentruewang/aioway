# Copyright (c) AIoWay Authors - All Rights Reserved

"The domains emitters take: sized seqs of float / int items, maybe with a range."

from aioway.t import (
    DTypeFamily,
    DTypeRefine,
    ItemDomain,
    RangeRefine,
    SeqDomain,
    float_range,
    float_tensor,
    int_range,
    int_tensor,
    sized_of,
)

__all__ = [
    "float_list",
    "float_range_list",
    "int_range_item",
    "int_list",
    "leaf_of",
    "family_of",
    "range_of",
]


def float_list(length: int, *shape: int) -> SeqDomain | ItemDomain:
    "Float examples of shape `[length, *shape]`."

    return sized_of(length, *shape, inner=float_tensor())


def float_range_list(
    low: float, high: float, length: int, *shape: int
) -> SeqDomain | ItemDomain:
    "Float examples of shape `[length, *shape]`, values in `[low, high]`."

    return sized_of(length, *shape, inner=float_range(low, high))


def int_range_item(low: int, high: int) -> ItemDomain:
    "One int per example, values in `[low, high]`."

    return int_range(low, high)


def int_list(length: int, *shape: int) -> SeqDomain | ItemDomain:
    "Int examples of shape `[length, *shape]`."

    return sized_of(length, *shape, inner=int_tensor())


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
