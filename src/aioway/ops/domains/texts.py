# Copyright (c) AIoWay Authors - All Rights Reserved

"Text domains: tokens."

from .core import AxisOrdering, SeqDomain
from .utils import int_range_domain, seq

__all__ = ["tokens_domain"]


def tokens_domain(vocab: int) -> SeqDomain:
    "`Temporal[int]`, `[T]`, token ids in `[0, vocab)`."

    return seq(int_range_domain(0, vocab - 1), AxisOrdering.TEMPORAL)
