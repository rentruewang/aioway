# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import tensordict as td
import torch

from aioway.ops import (
    Thunk,
    dict_gather_thunk,
    exec_thunk,
    tensor_thunk,
    tuple_gather_thunk,
    value_thunk,
)
from aioway.t import fake_mode

_T = torch.zeros(3)
_TD = td.TensorDict(a=torch.zeros(3))


@dcls.dataclass(frozen=True)
class Case:
    name: str
    left: Thunk
    right: Thunk
    same: bool


def _cases():
    yield Case("val", value_thunk(1), value_thunk(1), True)
    yield Case("val_diff", value_thunk(1), value_thunk(2), False)
    yield Case("tensor", tensor_thunk(_T), tensor_thunk(_T), True)
    yield Case("tensor_clone", tensor_thunk(_T), tensor_thunk(_T.clone()), False)
    yield Case("tdict", value_thunk(_TD), value_thunk(_TD), True)
    yield Case("tdict_clone", value_thunk(_TD), value_thunk(_TD.clone()), False)
    yield Case(
        "tdict_shared",
        value_thunk(_TD),
        value_thunk(_TD.clone(recurse=False)),
        True,
    )
    yield Case("nested", value_thunk({"a": (_T, 1)}), value_thunk({"a": (_T, 1)}), True)
    yield Case(
        "nested_diff",
        value_thunk({"a": (_T, 1)}),
        value_thunk({"a": (_T, 2)}),
        False,
    )
    yield Case(
        "op_field",
        value_thunk(tensor_thunk(_T)),
        value_thunk(tensor_thunk(_T)),
        True,
    )


@pytest.fixture(params=_cases(), ids=lambda c: c.name)
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_content(case: Case):
    "Same op and args, same content and hash."
    left = case.left.content
    right = case.right.content
    assert (left == right) is case.same
    assert (hash(left) == hash(right)) is case.same


def test_eq_identity():
    "`Thunk`s are compared by identity."
    x = value_thunk(1)
    assert x == x
    assert x != value_thunk(1)


def test_content_dep():
    left = tuple_gather_thunk(tensor_thunk(_T))
    right = tuple_gather_thunk(tensor_thunk(_T.clone()))
    assert left != right
    assert left.content == right.content


def test_content_diff():
    assert value_thunk(1).content == value_thunk(1).content
    assert value_thunk(1).content != value_thunk(2).content


def test_content_new_tensor():
    with fake_mode():
        a, b = torch.zeros(3), torch.zeros(3)
    assert tensor_thunk(a).content == tensor_thunk(a).content
    assert tensor_thunk(a).content != tensor_thunk(b).content


def test_dict_gather():
    op = dict_gather_thunk(a=value_thunk(1), b=value_thunk(2))
    assert exec_thunk(op) == frozendict(a=1, b=2)
