# Copyright (c) AIoWay Authors - All Rights Reserved

"Probability tspecs: distributions (logits)."

from .items import float_tensor_tspec
from .seqs import AxisOrdering, seq
from .tspecs import TSpec

__all__ = ["dist_tspec", "dists_tspec"]


def dist_tspec(size: int) -> TSpec:
    "Logits over `size` choices, `[size]`."

    return seq(float_tensor_tspec(), AxisOrdering.DISTRIBUTION, size)


def dists_tspec(size: int) -> TSpec:
    "`Temporal[dist]`, `[T, size]`, logits per step, e.g. a language model's."

    return seq(dist_tspec(size), AxisOrdering.TEMPORAL)
