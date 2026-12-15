# Copyright (c) AIoWay Authors - All Rights Reserved

"`create_idx`: fill an `Idx` from a `Dset`."

from aioway.io import Dset, Idx

from .cmds import func_cmd

__all__ = ["create_idx"]


@func_cmd()
def create_idx(idx: Idx, dset: Dset, /, *, batch_size: int = 1024) -> Idx:
    "Add every batch of `dset` (`[n, dim]` tensors) to `idx`, then return it."

    loader = dset.to_dataloader(batch_size=batch_size, collate_fn=dset.collate_fn)

    for batch in loader:
        idx.add(batch)

    return idx
