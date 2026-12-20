# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import operator
import typing
from collections import abc as cabc

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway._signs import CallSign
from aioway.ops import CallOp, ModuleCallThunk, OpThunk, Thunk, tensor_op
from aioway.ops._utils import exec_nested_ops


@dcls.dataclass
class Case:
    name: str
    func: cabc.Callable
    args: tuple
    kwargs: dict
    expected: typing.Any

    def __init__(
        self, name: str, func: cabc.Callable, expected, *args, **kwargs
    ) -> None:
        self.name = name
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.expected = expected

        for arg in *self.args, *self.kwargs.values():
            # FIXME: Thunk type as lazy TSpec #737
            if isinstance(arg, torch.Tensor):
                raise TypeError("Tensors should be wrapped.")


def _sub(a, b=0):
    return a - b


def call_cases():
    yield Case(
        "add",
        operator.add,
        torch.tensor(3),
        tensor_op(torch.tensor(1)).thunk(),
        tensor_op(torch.tensor(2)).thunk(),
    )
    yield Case(
        "kwargs",
        _sub,
        torch.tensor(3),
        tensor_op(torch.tensor(5)).thunk(),
        b=tensor_op(torch.tensor(2)).thunk(),
    )
    yield Case(
        "torch_add",
        torch.add,
        torch.full((3,), 3.0),
        tensor_op(torch.ones(3)).thunk(),
        tensor_op(torch.full((3,), 2.0)).thunk(),
    )
    yield Case(
        "torch_relu",
        torch.relu,
        torch.tensor([0.0, 0.0, 2.0]),
        tensor_op(torch.tensor([-1.0, 0.0, 2.0])).thunk(),
    )
    yield Case(
        "torch_sum",
        torch.sum,
        torch.tensor([3.0, 12.0]),
        tensor_op(torch.arange(6.0).reshape(2, 3)).thunk(),
        dim=1,
    )


def module_cases():
    layer = nn.Linear(2, 3)
    x = torch.randn(1, 2)
    yield Case("linear", layer, layer(x), tensor_op(x).thunk())


def all_cases():
    yield from call_cases()
    yield from module_cases()


def _case_id(case: Case) -> str:
    return case.name


@pytest.fixture(params=call_cases(), ids=_case_id)
def call_expr(request: pytest.FixtureRequest) -> Thunk:
    case: Case = request.param
    return CallOp(case.func).thunk(*case.args, **case.kwargs)


@pytest.fixture(params=module_cases(), ids=_case_id)
def module_expr(request: pytest.FixtureRequest) -> ModuleCallThunk:
    case: Case = request.param
    assert isinstance(case.func, nn.Module)
    return ModuleCallThunk(func=case.func, args=case.args, kwargs=case.kwargs)


@pytest.fixture(params=all_cases(), ids=_case_id)
def any_case(request: pytest.FixtureRequest) -> Case:
    return request.param


@pytest.fixture
def any_expr(any_case: Case) -> Thunk:
    if isinstance(any_case.func, nn.Module):
        return ModuleCallThunk(
            func=any_case.func, args=any_case.args, kwargs=any_case.kwargs
        )
    return CallOp(any_case.func).thunk(*any_case.args, **any_case.kwargs)


def test_call(any_expr: Thunk, any_case: Case):
    tt.assert_close(any_expr(), any_case.expected)


def test_module_call(module_expr: ModuleCallThunk):
    tt.assert_close(module_expr(), module_expr.func(*exec_nested_ops(module_expr.args)))


def test_inputs_nested(call_expr: Thunk):
    outer = CallOp(lambda x: x).thunk(call_expr)

    found = list(outer.__deps__)
    assert len(found) == 1
    assert found[0] is call_expr


def test_sign(any_expr: Thunk):
    owner = any_expr.op if isinstance(any_expr, OpThunk) else any_expr
    assert isinstance(typing.cast(typing.Any, owner).sign, CallSign)
