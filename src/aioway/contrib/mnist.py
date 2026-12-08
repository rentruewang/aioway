# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib

import tensordict as td
from torchvision import datasets as tvdsets
from torchvision.transforms import v2 as tvt

from aioway.cmds.nets import float_range_list_domain, int_range_item_domain
from aioway.io import InputTarget, InputTargetLikeDset
from aioway.ops import ItemDomain, SeqDomain

__all__ = ["MnistDataset"]


class MnistDataset(InputTargetLikeDset):
    def __init__(self) -> None:
        self._mnist = tvdsets.MNIST(pathlib.Path.home(), download=True)

    def __len__(self) -> int:
        return len(self._mnist)

    def __getitem__(self, idx) -> InputTarget:
        x, y = self._mnist[idx]
        x = tvt.ToTensor()(x)
        return InputTarget(x, y)

    def __getitems__(self, idx):
        return td.stack([self[i] for i in idx])

    @property
    def input_domain(self) -> SeqDomain | ItemDomain:
        "`ToTensor` gives `[1, 28, 28]` in `[0, 1]`."

        return float_range_list_domain(0, 1, 1, 28, 28)

    @property
    def target_domain(self) -> ItemDomain:
        return int_range_item_domain(0, 9)

    @property
    def collate_fn(self):
        return lambda x: x
