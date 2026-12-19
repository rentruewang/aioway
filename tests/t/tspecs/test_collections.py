# Copyright (c) AIoWay Authors - All Rights Reserved

import typing
from collections import abc as cabc

import pytest
import torch

from aioway.ops import GatherThunk, TensorThunk, Thunk
from aioway.t import (
    NotNullTSpec,
    TupleTSpec,
    UnitTSpec,
    dict_tspec,
    float_tensor_tspec,
    int_range_tspec,
    int_tensor_tspec,
    tuple_tspec,
)

F, I = float_tensor_tspec(), int_tensor_tspec()


def test_tuple_ok():
    assert (torch.rand(2), torch.arange(3)) in tuple_tspec(F, I)


@pytest.mark.parametrize(
    "obj",
    [
        (torch.rand(2),),
        (torch.rand(2), torch.rand(3)),
        [torch.rand(2), torch.arange(3)],
    ],
)
def test_tuple_bad(obj):
    assert obj not in tuple_tspec(F, I)


@pytest.mark.parametrize(
    "obj",
    [
        {"a": torch.rand(2)},
        {"a": torch.rand(2), "b": torch.arange(2)},
        {"a": torch.rand(2), "c": torch.rand(3)},
    ],
)
def test_dict_ok(obj):
    assert obj in dict_tspec({"a": F}, optional={"b": I})


@pytest.mark.parametrize(
    "obj",
    [
        {},
        {"b": torch.arange(2)},
        {"a": torch.rand(2), "b": torch.rand(2)},
    ],
)
def test_dict_bad(obj):
    assert obj not in dict_tspec({"a": F}, optional={"b": I})


def test_sub():
    assert tuple_tspec(int_range_tspec(0, 9)).is_sub(tuple_tspec(I))
    assert tuple_tspec(I).is_sub(NotNullTSpec())
    assert not tuple_tspec(I).is_sub(tuple_tspec(I, I))
    assert not dict_tspec({"a": F}).is_sub(dict_tspec({"b": F}))


class Noop(Thunk):
    @property
    def __required_tspecs__(self) -> cabc.Sequence[typing.Any]:
        return []

    def _effect_order(self) -> tuple[tuple[Thunk, Thunk], ...]:
        return ()

    def _infer_tspec(self) -> UnitTSpec:
        return UnitTSpec()

    def execute(self) -> None:
        return None


def test_gather():
    pure = TensorThunk(torch.rand(2))
    assert isinstance(GatherThunk((pure, pure)).__tspec__, TupleTSpec)
    assert GatherThunk((pure, pure)).__pure__
    assert not GatherThunk((pure, Noop())).__pure__
