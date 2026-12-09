# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch.utils import data as du

from aioway.cmds.nets import float_list_domain, int_range_item_domain
from aioway.io import DatasetIdxDset, IdxComposedDset, InputTargetDset
from aioway.ops import tdict_domain


def _dset(domain, *shape: int) -> DatasetIdxDset:
    return DatasetIdxDset(du.TensorDataset(torch.rand(4, *shape)), domain)


def test_dset_domain():
    assert _dset(float_list_domain(3), 3).__domain__ == float_list_domain(3)


def test_composed_domain():
    dset = IdxComposedDset(
        x=_dset(float_list_domain(3), 3), y=_dset(float_list_domain(2), 2)
    )
    assert dset.__domain__ == tdict_domain(
        {"x": float_list_domain(3), "y": float_list_domain(2)}
    )


def test_input_target_domain():
    dset = InputTargetDset(
        _dset(float_list_domain(3), 3), _dset(int_range_item_domain(0, 9))
    )
    assert dset.__domain__ == tdict_domain(
        {"input": float_list_domain(3), "target": int_range_item_domain(0, 9)}
    )
