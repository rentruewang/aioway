# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import tensordict as td
import torch

from aioway.ops import Op, TensorOp, ValueOp
from aioway.t import fake_mode

_T = torch.zeros(3)
_TD = td.TensorDict(a=torch.zeros(3))


@dcls.dataclass(frozen=True)
class Case:
    name: str
    left: Op
    right: Op
    same: bool


def _cases():
    yield Case("val", ValueOp(1), ValueOp(1), True)
    yield Case("val_diff", ValueOp(1), ValueOp(2), False)
    yield Case("tensor", TensorOp(_T), TensorOp(_T), True)
    yield Case("tensor_clone", TensorOp(_T), TensorOp(_T.clone()), False)
    yield Case("tdict", ValueOp(_TD), ValueOp(_TD), True)
    yield Case("tdict_clone", ValueOp(_TD), ValueOp(_TD.clone()), False)
    yield Case("tdict_shared", ValueOp(_TD), ValueOp(_TD.clone(recurse=False)), True)
    yield Case("nested", ValueOp({"a": (_T, 1)}), ValueOp({"a": (_T, 1)}), True)
    yield Case("nested_diff", ValueOp({"a": (_T, 1)}), ValueOp({"a": (_T, 2)}), False)
    yield Case("op_field", ValueOp(TensorOp(_T)), ValueOp(TensorOp(_T)), True)
    yield Case("type_diff", ValueOp(_T), TensorOp(_T), False)


@pytest.fixture(params=_cases(), ids=lambda c: c.name)
def case(request: pytest.FixtureRequest) -> Case:
    return request.param


def test_eq_hash(case: Case):
    assert (case.left == case.right) is case.same
    assert (hash(case.left) == hash(case.right)) is case.same


def test_shallow_dep():
    left, right = ValueOp(TensorOp(_T)), ValueOp(TensorOp(_T.clone()))
    assert left != right
    assert left.shallow == right.shallow


def test_shallow_diff():
    assert ValueOp(1).shallow == ValueOp(1).shallow
    assert ValueOp(1).shallow != ValueOp(2).shallow
    assert ValueOp(_T).shallow != TensorOp(_T).shallow


def test_shallow_new_tensor():
    with fake_mode():
        a, b = torch.zeros(3), torch.zeros(3)
    assert TensorOp(a).shallow == TensorOp(a).shallow
    assert TensorOp(a).shallow != TensorOp(b).shallow
