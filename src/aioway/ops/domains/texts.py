# Copyright (c) AIoWay Authors - All Rights Reserved

"Text domains: tokens."

from .core import AxisOrdering, SeqDomain
from .utils import int_range_domain, seq

__all__ = ["tokens_domain", "mask_domain"]


def tokens_domain(vocab: int) -> SeqDomain:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    return seq(int_range_domain(0, vocab - 1), AxisOrdering.TEMPORAL)


def mask_domain() -> SeqDomain:
    "`Spatial[{0, 1}]`, `[T]`, 1 = attend, 0 = padding. E.g. `attention_mask`."

    return seq(int_range_domain(0, 1), AxisOrdering.SPATIAL)
