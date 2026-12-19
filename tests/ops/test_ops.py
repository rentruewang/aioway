# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import tensordict as td
import torch

from aioway.ops import TensorThunk, Thunk, ValueThunk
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
    yield Case("val", ValueThunk(1), ValueThunk(1), True)
    yield Case("val_diff", ValueThunk(1), ValueThunk(2), False)
    yield Case("tensor", TensorThunk(_T), TensorThunk(_T), True)
    yield Case("tensor_clone", TensorThunk(_T), TensorThunk(_T.clone()), False)
    yield Case("tdict", ValueThunk(_TD), ValueThunk(_TD), True)
    yield Case("tdict_clone", ValueThunk(_TD), ValueThunk(_TD.clone()), False)
    yield Case(
        "tdict_shared", ValueThunk(_TD), ValueThunk(_TD.clone(recurse=False)), True
    )
    yield Case("nested", ValueThunk({"a": (_T, 1)}), ValueThunk({"a": (_T, 1)}), True)
    yield Case(
        "nested_diff", ValueThunk({"a": (_T, 1)}), ValueThunk({"a": (_T, 2)}), False
    )
    yield Case(
        "op_field", ValueThunk(TensorThunk(_T)), ValueThunk(TensorThunk(_T)), True
    )
    yield Case("type_diff", ValueThunk(_T), TensorThunk(_T), False)


@pytest.fixture(params=_cases(), ids=lambda c: c.name)
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_eq_hash(case: Case):
    assert (case.left == case.right) is case.same
    assert (hash(case.left) == hash(case.right)) is case.same


def test_content_dep():
    left, right = ValueThunk(TensorThunk(_T)), ValueThunk(TensorThunk(_T.clone()))
    assert left != right
    assert left.content == right.content


def test_content_diff():
    assert ValueThunk(1).content == ValueThunk(1).content
    assert ValueThunk(1).content != ValueThunk(2).content
    assert ValueThunk(_T).content != TensorThunk(_T).content


def test_content_new_tensor():
    with fake_mode():
        a, b = torch.zeros(3), torch.zeros(3)
    assert TensorThunk(a).content == TensorThunk(a).content
    assert TensorThunk(a).content != TensorThunk(b).content
