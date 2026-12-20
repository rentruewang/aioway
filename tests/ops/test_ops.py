# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import tensordict as td
import torch

from aioway.ops import GatherThunk, Thunk, ValueOp, tensor_op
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
    yield Case("val", ValueOp().thunk(1), ValueOp().thunk(1), True)
    yield Case("val_diff", ValueOp().thunk(1), ValueOp().thunk(2), False)
    yield Case("tensor", tensor_op().thunk(_T), tensor_op().thunk(_T), True)
    yield Case(
        "tensor_clone", tensor_op().thunk(_T), tensor_op().thunk(_T.clone()), False
    )
    yield Case("tdict", ValueOp().thunk(_TD), ValueOp().thunk(_TD), True)
    yield Case("tdict_clone", ValueOp().thunk(_TD), ValueOp().thunk(_TD.clone()), False)
    yield Case(
        "tdict_shared",
        ValueOp().thunk(_TD),
        ValueOp().thunk(_TD.clone(recurse=False)),
        True,
    )
    yield Case(
        "nested", ValueOp().thunk({"a": (_T, 1)}), ValueOp().thunk({"a": (_T, 1)}), True
    )
    yield Case(
        "nested_diff",
        ValueOp().thunk({"a": (_T, 1)}),
        ValueOp().thunk({"a": (_T, 2)}),
        False,
    )
    yield Case(
        "op_field",
        ValueOp().thunk(tensor_op().thunk(_T)),
        ValueOp().thunk(tensor_op().thunk(_T)),
        True,
    )


@pytest.fixture(params=_cases(), ids=lambda c: c.name)
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_eq_hash(case: Case):
    assert (case.left == case.right) is case.same
    assert (hash(case.left) == hash(case.right)) is case.same


def test_content_dep():
    left = GatherThunk((tensor_op().thunk(_T),))
    right = GatherThunk((tensor_op().thunk(_T.clone()),))
    assert left != right
    assert left.content == right.content


def test_content_diff():
    assert ValueOp().thunk(1).content == ValueOp().thunk(1).content
    assert ValueOp().thunk(1).content != ValueOp().thunk(2).content


def test_content_new_tensor():
    with fake_mode():
        a, b = torch.zeros(3), torch.zeros(3)
    assert tensor_op().thunk(a).content == tensor_op().thunk(a).content
    assert tensor_op().thunk(a).content != tensor_op().thunk(b).content
