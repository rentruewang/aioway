# Copyright (c) AIoWay Authors - All Rights Reserved

from torch import nn

from aioway.ops import Op
from aioway.ops._utils import ModuleKey, module_eq


def test_same():
    m = nn.Linear(2, 2)
    assert module_eq(m, m)


def test_shared_params():
    a = nn.Linear(2, 2)
    b = nn.Linear(2, 2)
    b.weight = a.weight
    b.bias = a.bias
    assert module_eq(a, b)
    assert ModuleKey(a) == ModuleKey(b)
    assert hash(ModuleKey(a)) == hash(ModuleKey(b))


def test_diff_params():
    assert not module_eq(nn.Linear(2, 2), nn.Linear(2, 2))


def test_diff_config():
    assert module_eq(nn.Dropout(0.1), nn.Dropout(0.1))
    assert not module_eq(nn.Dropout(0.1), nn.Dropout(0.5))


def test_diff_type():
    assert not module_eq(nn.ReLU(), nn.Tanh())


def test_nested():
    lin = nn.Linear(2, 2)
    a = nn.Sequential(lin, nn.Dropout(0.1))
    assert module_eq(a, nn.Sequential(lin, nn.Dropout(0.1)))
    assert not module_eq(a, nn.Sequential(lin, nn.Dropout(0.5)))


class _Xs(nn.Module):
    def __init__(self, xs: list[int]) -> None:
        super().__init__()
        self.xs = xs


def test_list_config():
    assert module_eq(_Xs([1, 2]), _Xs([1, 2]))
    assert not module_eq(_Xs([1, 2]), _Xs([1, 3]))


def test_op_eq():
    class _Drop(Op):
        def __init__(self, p: float) -> None:
            super().__init__()
            self.p = p

        def forward(self, x):
            return x

    assert _Drop(0.1) == _Drop(0.1)
    assert hash(_Drop(0.1)) == hash(_Drop(0.1))
    assert _Drop(0.1) != _Drop(0.5)
