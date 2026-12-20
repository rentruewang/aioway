# Copyright (c) AIoWay Authors - All Rights Reserved

from torch import nn

from aioway.ops._utils import ModuleKey, module_eq


def test_same():
    m = nn.Linear(2, 2)
    assert module_eq(m, m)


def test_shared_params():
    a = nn.Linear(2, 2)
    b = nn.Linear(2, 2)
    b.weight, b.bias = a.weight, a.bias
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
