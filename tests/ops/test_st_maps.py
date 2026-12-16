# Copyright (c) AIoWay Authors - All Rights Reserved

import json

import pytest
import torch
from safetensors import torch as st_torch
from torch import nn

from aioway.ops import MapInit, ModuleRebuilder, SafetensorsMap


def _build():
    return nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))


@pytest.fixture
def model():
    return _build()


def _rebuild(folder):
    with SafetensorsMap.from_pretrained(folder) as weights:
        return ModuleRebuilder(MapInit(weights=weights))(_build())


def _same(a, b):
    for (k, x), y in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(x, y), k


def test_single(tmp_path, model):
    st_torch.save_file(model.state_dict(), tmp_path / "model.safetensors")

    _same(model, _rebuild(tmp_path))


def test_sharded(tmp_path, model):
    state = model.state_dict()
    shards = {
        "a.safetensors": ["0.weight", "0.bias"],
        "b.safetensors": [k for k in state if not k.startswith("0.")],
    }

    for file, keys in shards.items():
        st_torch.save_file({k: state[k] for k in keys}, tmp_path / file)

    weight_map = {k: file for file, keys in shards.items() for k in keys}
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    _same(model, _rebuild(tmp_path))


def test_keys(tmp_path, model):
    st_torch.save_file(model.state_dict(), tmp_path / "model.safetensors")
    with SafetensorsMap.from_pretrained(tmp_path) as weights:
        assert set(weights) == set(model.state_dict())
        assert "0.weight" in weights
        assert "nope" not in weights
