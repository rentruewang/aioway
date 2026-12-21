# Copyright (c) AIoWay Authors - All Rights Reserved

"Lazy `name -> tensor` mapping over `safetensors` checkpoints."

import contextlib as ctxl
import json
import os
import pathlib
import typing
from collections import abc as cabc

import huggingface_hub as hf_hub
import safetensors
import torch

__all__ = ["SafetensorsMap"]

_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"


class SafetensorsMap(cabc.Mapping[str, torch.Tensor]):
    "Each tensor is read from its file (memory mapped) only when looked up."

    def __init__(self, handles: cabc.Iterable[safetensors.safe_open]) -> None:
        self._owner = {k: h for h in handles for k in h.keys()}

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._owner[name].get_tensor(name)

    def __contains__(self, name: object) -> bool:
        # The default one reads the tensor.
        return name in self._owner

    def __iter__(self) -> cabc.Iterator[str]:
        return iter(self._owner)

    def __len__(self) -> int:
        return len(self._owner)

    @classmethod
    @ctxl.contextmanager
    def from_pretrained(
        cls, path_or_repo: str | os.PathLike, **kwargs: typing.Any
    ) -> cabc.Generator[typing.Self]:
        """
        Load from a local folder or a Hub repo id, sharded or not.

        The files are open only inside the `with` scope.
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

        # Multiple files, has an index.
        if (index := folder / _INDEX).is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            files = [folder / s for s in sorted(shards)]

        # Single file.
        else:
            files = [folder / _SINGLE]

        with ctxl.ExitStack() as stack:
            yield cls(
                stack.enter_context(safetensors.safe_open(f, framework="pt"))
                for f in files
            )
