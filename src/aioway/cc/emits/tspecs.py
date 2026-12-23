# Copyright (c) AIoWay Authors - All Rights Reserved

"The tspecs emitters take: sized seqs of float / int items, maybe with a range."

from aioway.t import (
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
