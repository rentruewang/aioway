# Copyright (c) AIoWay Authors - All Rights Reserved

"`Dedup`: remove duplicated rows of a dataset, batch by batch."

import dataclasses as dcls
import typing

import numpy as np

from aioway._pytrees import tree_map
from aioway.cmds.cmds import iter_cmd
from aioway.io import IdxDset
from aioway.t import TKey

__all__ = ["Dedup"]


@iter_cmd()
@dcls.dataclass(eq=False)
class Dedup:
    """
    Yields `dset`'s batches without the rows seen before, the first one wins.
    Same `__domain__` as `dset`. One step is one source batch, maybe empty.

    Only the hashes and indices are kept, on a hash hit the earlier rows are fetched again.
    """

    dset: IdxDset
    "The dataset to deduplicate."
    _: dcls.KW_ONLY
    batch_size: int
    "Rows per step."
    _seen: dict[int, list[int]] = dcls.field(default_factory=dict, init=False)
    "Hash of a kept row -> its indices in `dset`."
    _pos: int = dcls.field(default=0, init=False)
    "Index of the next row to read."

    def __iter__(self):
        return self

    def __next__(self) -> typing.Any:
        if self._pos >= len(self.dset):
            raise StopIteration

        idx = np.arange(self._pos, min(self._pos + self.batch_size, len(self.dset)))
        batch = self.dset.__getitems__(idx)

        keep: list[int] = []
        for in_batch_idx, actual_idx in enumerate(idx):
            if self._check_if_new(self._row(batch, in_batch_idx), int(actual_idx)):
                keep.append(in_batch_idx)

        self._pos += len(idx)
        return tree_map(lambda t: t[keep], batch)

    def __length_hint__(self) -> int:
        return -(-(len(self.dset) - self._pos) // self.batch_size)

    def _check_if_new(self, row: typing.Any, index: int) -> bool:
        "Record `row` at `index`, false if it's a duplicate."

        key = TKey(row)
        same = self._seen.setdefault(hash(key), [])

        # The equal actually comapres the content of the tensors.
        if any(key == TKey(self.dset[j]) for j in same):
            return False

        same.append(index)
        return True

    @staticmethod
    def _row(batch: typing.Any, i: int) -> typing.Any:
        return tree_map(lambda t: t[i], batch)
