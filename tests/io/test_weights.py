# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls

import pytest
import torch
from torch import nn

from aioway.io import WeightStore
from aioway.ops import ModuleRebuilder, NnInit


@pytest.fixture
def store(tmp_path):
    return WeightStore(tmp_path)


@pytest.fixture
def model():
    return nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))


def test_append_grows(store, model):
    "Each `append` adds one version."

    assert len(store) == 0
    store.append(model)
    store.append(model)
    assert len(store) == 2


def test_save_rebuild(store, model):
    "Rebuilding from a saved version gives back the same weights."

    store.append(model)
    new = ModuleRebuilder(store[-1])(model)

    for (k, a), b in zip(model.state_dict().items(), new.state_dict().values()):
        assert torch.equal(a, b), k


def test_load_some(store, model):
    "Saved names are loaded, names not in the version use the fallback."

    saved = nn.Sequential(nn.Linear(3, 4))
    store.append(saved)
    bigger = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 4, bias=False))

    init = dcls.replace(store[-1], fallback=NnInit.ones())
    new = ModuleRebuilder(init)(bigger)

    assert torch.equal(_cast_tensor(new[0].weight), _cast_tensor(saved[0].weight))
    assert torch.all(_cast_tensor(new[1].weight) == 1)


def _cast_tensor(item):
    assert isinstance(item, torch.Tensor)
    return item


def test_index_error(store):
    "Indexing past the saved versions raises `IndexError`."

    with pytest.raises(IndexError):
        store[0]
