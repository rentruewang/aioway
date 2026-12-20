# Copyright (c) AIoWay Authors - All Rights Reserved


import pytest
import torch

from aioway.ops import GatherThunk, TensorThunk
from aioway.t import (
    TupleTSpec,
    dict_tspec,
    float_tensor_tspec,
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


def test_gather():
    pure = TensorThunk(torch.rand(2))
    assert isinstance(GatherThunk((pure, pure)).__tspec__, TupleTSpec)
