# Copyright (c) AIoWay Authors - All Rights Reserved

"Versioned model weights, a folder per version, a file per weight."

import dataclasses as dcls
import pathlib

import tensordict as td
import torch
from torch import nn

from aioway.ops import Init, NoInit

__all__ = ["ModuleWeights", "WeightStore"]


class ModuleWeights(Init):
    """
    A saved version, as an `Init`.

    Fills a tensor with the saved weight of the same name,
    or with `fallback` if the name is not saved.
    """

    folder: pathlib.Path
    "The folder of this version, a `tensordict` memmap."

    default: Init = dcls.field(default_factory=NoInit)
    "For the names not in this version."

    def init(self, name: str, tensor: torch.Tensor, /) -> None:
        saved = td.TensorDict.load_memmap(self.folder)

        if name in saved.keys():
            # Copy due to memmap.
            tensor.copy_(saved[name])
        else:
            self.default(name, tensor)


@dcls.dataclass(frozen=True)
class WeightStore:
    """
    A list of `Version`s, stored as `<root>/v<index>` folders.

    Exposes a `list` like API.
    """

    root: pathlib.Path

    def __len__(self) -> int:
        return len(list(self.root.glob("v[0-9]*")))

    def __getitem__(self, idx: int) -> ModuleWeights:
        idx = range(len(self))[idx]
        return ModuleWeights(folder=self._folder(idx))

    def append(self, module: nn.Module) -> ModuleWeights:
        "Save `module.state_dict()` as a new version."

        version = ModuleWeights(folder=self._folder(len(self)))
        state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
        td.TensorDict(state, batch_size=[]).memmap(version.folder)
        return version

    def _folder(self, idx: int) -> pathlib.Path:
        return self.root / f"v{idx:04d}"
