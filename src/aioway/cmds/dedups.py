# Copyright (c) AIoWay Authors - All Rights Reserved

"`dedup`: remove duplicated rows of a dataset, batch by batch."

import typing
from collections import abc as cabc

import numpy as np

from aioway._pytrees import tree_map
from aioway.cmds.cmds import iter_cmd
from aioway.io import IdxDset
from aioway.t import TKey

__all__ = ["dedup"]


@iter_cmd()
def dedup(dset: IdxDset, /, *, batch_size: int) -> cabc.Generator[typing.Any]:
    """
    Yields `dset`'s batches without the rows seen before, the first one wins.
    Same `__domain__` as `dset`. One step is one source batch, maybe empty.

    Only the hashes and indices are kept, on a hash hit the earlier rows are fetched again.
    """

    # Hash of a kept row -> its indices in `dset`.
    seen: dict[int, list[int]] = {}

    def is_new(row: typing.Any, index: int) -> bool:
        key = TKey(row)
        same = seen.setdefault(hash(key), [])

        # The equal actually comapres the content of the tensors.
        if any(key == TKey(dset[j]) for j in same):
            return False

        same.append(index)
        return True

    for start in range(0, len(dset), batch_size):
        idx = np.arange(start, min(start + batch_size, len(dset)))
        batch = dset.__getitems__(idx)

        keep = [
            i
            for i, actual in enumerate(idx)
            if is_new(tree_map(lambda t: t[i], batch), int(actual))
        ]
        yield tree_map(lambda t: t[keep], batch)
