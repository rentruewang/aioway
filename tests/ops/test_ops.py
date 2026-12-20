# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import tensordict as td
import torch

from aioway.ops import GatherOp, TensorOp, Thunk, ValueOp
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
    yield Case("val", ValueOp(1).thunk(), ValueOp(1).thunk(), True)
    yield Case("val_diff", ValueOp(1).thunk(), ValueOp(2).thunk(), False)
    yield Case("tensor", TensorOp(_T).thunk(), TensorOp(_T).thunk(), True)
    yield Case(
        "tensor_clone", TensorOp(_T).thunk(), TensorOp(_T.clone()).thunk(), False
    )
    yield Case("tdict", ValueOp(_TD).thunk(), ValueOp(_TD).thunk(), True)
    yield Case("tdict_clone", ValueOp(_TD).thunk(), ValueOp(_TD.clone()).thunk(), False)
    yield Case(
        "tdict_shared",
        ValueOp(_TD).thunk(),
        ValueOp(_TD.clone(recurse=False)).thunk(),
        True,
    )
    yield Case(
        "nested", ValueOp({"a": (_T, 1)}).thunk(), ValueOp({"a": (_T, 1)}).thunk(), True
    )
    yield Case(
        "nested_diff",
        ValueOp({"a": (_T, 1)}).thunk(),
        ValueOp({"a": (_T, 2)}).thunk(),
        False,
    )
    yield Case(
        "op_field",
        ValueOp(TensorOp(_T).thunk()).thunk(),
        ValueOp(TensorOp(_T).thunk()).thunk(),
        True,
    )
    yield Case("type_diff", ValueOp(_T).thunk(), TensorOp(_T).thunk(), False)


@pytest.fixture(params=_cases(), ids=lambda c: c.name)
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_eq_hash(case: Case):
    assert (case.left == case.right) is case.same
    assert (hash(case.left) == hash(case.right)) is case.same


def test_content_dep():
    left, right = (
        GatherOp().thunk(TensorOp(_T).thunk()),
        GatherOp().thunk(TensorOp(_T.clone()).thunk()),
    )
    assert left != right
    assert left.content == right.content


def test_content_diff():
    assert ValueOp(1).thunk().content == ValueOp(1).thunk().content
    assert ValueOp(1).thunk().content != ValueOp(2).thunk().content
    assert ValueOp(_T).thunk().content != TensorOp(_T).thunk().content


def test_content_new_tensor():
    with fake_mode():
        a, b = torch.zeros(3), torch.zeros(3)
    assert TensorOp(a).thunk().content == TensorOp(a).thunk().content
    assert TensorOp(a).thunk().content != TensorOp(b).thunk().content
