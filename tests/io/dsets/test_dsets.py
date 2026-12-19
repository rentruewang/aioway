# Copyright (c) AIoWay Authors - All Rights Reserved

import torch
from torch.utils import data as du

from aioway.cc.emits import float_list_tspec, int_range_item_tspec
from aioway.io import DatasetIdxDset, IdxComposedDset, InputTargetDset
from aioway.t import tdict_tspec


def _dset(tspec, *shape: int) -> DatasetIdxDset:
    return DatasetIdxDset(du.TensorDataset(torch.rand(4, *shape)), tspec)


def test_dset_tspec():
    assert _dset(float_list_tspec(3), 3).__tspec__ == float_list_tspec(3)


def test_composed_tspec():
    dset = IdxComposedDset(
        x=_dset(float_list_tspec(3), 3), y=_dset(float_list_tspec(2), 2)
    )
    assert dset.__tspec__ == tdict_tspec(
        {"x": float_list_tspec(3), "y": float_list_tspec(2)}
    )


def test_input_target_tspec():
    dset = InputTargetDset(
        _dset(float_list_tspec(3), 3), _dset(int_range_item_tspec(0, 9))
    )
    assert dset.__tspec__ == tdict_tspec(
        {"input": float_list_tspec(3), "target": int_range_item_tspec(0, 9)}
    )
