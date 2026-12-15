# Copyright (c) AIoWay Authors - All Rights Reserved

"Versioned model weights, a folder per version, a file per weight."

import dataclasses as dcls
import pathlib

import tensordict as td
from torch import nn

from aioway.ops import MemmapInit, NoInit

__all__ = ["WeightStore"]


@dcls.dataclass(frozen=True)
class WeightStore:
    """
    A list of `Version`s, stored as `<root>/v<index>` folders.

    Exposes a `list` like API.
    """

    root: pathlib.Path

    def __len__(self) -> int:
        return len(list(self.root.glob("v[0-9]*")))

    def __getitem__(self, idx: int) -> MemmapInit:
        idx = range(len(self))[idx]
        return MemmapInit.load(self._folder(idx), default=NoInit())

    def append(self, module: nn.Module) -> MemmapInit:
        "Save `module.state_dict()` as a new version."

        state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
        td.TensorDict(state, batch_size=[]).memmap(self._folder(len(self)))
        return self[-1]

    def _folder(self, idx: int) -> pathlib.Path:
        return self.root / f"v{idx:04d}"
