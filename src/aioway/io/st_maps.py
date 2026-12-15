# Copyright (c) AIoWay Authors - All Rights Reserved

"Lazy `name -> tensor` mapping over `safetensors` checkpoints."

import json
import os
import pathlib
import typing
from collections import abc as cabc

import huggingface_hub as hf_hub
import torch
from safetensors import safe_open

__all__ = ["SafetensorsMap"]

_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"


class SafetensorsMap(cabc.Mapping[str, torch.Tensor]):
    "Each tensor is read from its file (memory mapped) only when looked up."

    def __init__(self, files: cabc.Iterable[str | os.PathLike]) -> None:
        handles = [safe_open(f, framework="pt") for f in files]
        self._owner = {k: h for h in handles for k in h.keys()}

    @classmethod
    def from_pretrained(
        cls, path_or_repo: str | os.PathLike, **kwargs: typing.Any
    ) -> typing.Self:
        """
        Load from a local folder or a Hub repo id, sharded or not.

        `kwargs` go to `huggingface_hub.snapshot_download` (e.g. `revision`).
        """

        folder = pathlib.Path(path_or_repo)

        if not folder.is_dir():
            folder = pathlib.Path(
                hf_hub.snapshot_download(
                    str(path_or_repo),
                    allow_patterns=[_INDEX, "*.safetensors"],
                    **kwargs,
                )
            )

        index = folder / _INDEX

        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            return cls(folder / s for s in sorted(shards))
        else:
            return cls([folder / _SINGLE])

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._owner[name].get_tensor(name)

    def __contains__(self, name: object) -> bool:
        # The default one reads the tensor.
        return name in self._owner

    def __iter__(self) -> cabc.Iterator[str]:
        return iter(self._owner)

    def __len__(self) -> int:
        return len(self._owner)
