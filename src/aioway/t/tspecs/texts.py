# Copyright (c) AIoWay Authors - All Rights Reserved

"Text tspecs: tokens."

from .seqs import AxisOrdering
from .tspecs import TSpec
from .utils import int_range_tspec, seq

__all__ = ["tokens_tspec", "mask_tspec"]


def tokens_tspec(vocab: int) -> TSpec:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    return seq(int_range_tspec(0, vocab - 1), AxisOrdering.TEMPORAL)


def mask_tspec() -> TSpec:
    "`Spatial[{0, 1}]`, `[T]`, 1 = attend, 0 = padding. E.g. `attention_mask`."

    return seq(int_range_tspec(0, 1), AxisOrdering.SPATIAL)
