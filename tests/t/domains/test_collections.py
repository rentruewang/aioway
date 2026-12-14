# Copyright (c) AIoWay Authors - All Rights Reserved

import typing
from collections import abc as cabc

import pytest
import torch

from aioway.ops import GatherOp, Op, TensorOp
from aioway.t import (
    NotNullDomain,
    TupleDomain,
    UnitDomain,
    dict_domain,
    float_tensor_domain,
    int_range_domain,
    int_tensor_domain,
    tuple_domain,
)

F, I = float_tensor_domain(), int_tensor_domain()


def test_tuple_ok():
    assert (torch.rand(2), torch.arange(3)) in tuple_domain(F, I)


@pytest.mark.parametrize(
    "obj",
    [
        (torch.rand(2),),
        (torch.rand(2), torch.rand(3)),
        [torch.rand(2), torch.arange(3)],
    ],
)
def test_tuple_bad(obj):
    assert obj not in tuple_domain(F, I)


@pytest.mark.parametrize(
    "obj",
    [
        {"a": torch.rand(2)},
        {"a": torch.rand(2), "b": torch.arange(2)},
        {"a": torch.rand(2), "c": torch.rand(3)},
    ],
)
def test_dict_ok(obj):
    assert obj in dict_domain({"a": F}, optional={"b": I})


@pytest.mark.parametrize(
    "obj",
    [
        {},
        {"b": torch.arange(2)},
        {"a": torch.rand(2), "b": torch.rand(2)},
    ],
)
def test_dict_bad(obj):
    assert obj not in dict_domain({"a": F}, optional={"b": I})


def test_sub():
    assert tuple_domain(int_range_domain(0, 9)).is_sub(tuple_domain(I))
    assert tuple_domain(I).is_sub(NotNullDomain())
    assert not tuple_domain(I).is_sub(tuple_domain(I, I))
    assert not dict_domain({"a": F}).is_sub(dict_domain({"b": F}))


class Noop(Op):
    @property
    def __required_domains__(self) -> cabc.Sequence[typing.Any]:
        return []

    def _effect_order(self) -> tuple[tuple[Op, Op], ...]:
        return ()

    def _infer_domain(self) -> UnitDomain:
        return UnitDomain()

    def execute(self) -> None:
        return None


def test_gather():
    pure = TensorOp(torch.rand(2))
    assert isinstance(GatherOp((pure, pure)).__domain__, TupleDomain)
    assert GatherOp((pure, pure)).__pure__
    assert not GatherOp((pure, Noop())).__pure__
