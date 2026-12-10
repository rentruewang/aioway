# Copyright (c) AIoWay Authors - All Rights Reserved

"Probability domains: distributions (logits)."

from .core import AxisOrdering, SeqDomain
from .utils import float_tensor_domain, seq

__all__ = ["dist_domain", "dists_domain"]


def dist_domain(size: int) -> SeqDomain:
    "Logits over `size` choices, `[size]`."

    return seq(float_tensor_domain(), AxisOrdering.DISTRIBUTION, size)


def dists_domain(size: int) -> SeqDomain:
    "`Temporal[dist]`, `[T, size]`, logits per step, e.g. a language model's."

    return seq(dist_domain(size), AxisOrdering.TEMPORAL)
