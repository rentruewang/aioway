# Copyright (c) AIoWay Authors - All Rights Reserved

"Torchrl `TensorSpec` -> `TSpec`."

lazy from torchrl import data as trl

from .items import dtype_tspec, range_tspec, tdict_tspec, tensor_tspec
from .seqs import sized_tspec
from .tspecs import TSpec

__all__ = ["trl_tspec"]


def trl_tspec(spec: trl.TensorSpec, /) -> TSpec:
    "Convert a torchrl spec. Raises `NotImplementedError` if a `TSpec` can't express it."

    item = lambda: tensor_tspec() & dtype_tspec(spec.dtype)
    sized = lambda inner: sized_tspec(*spec.shape, inner=inner)

    match spec:
        # Subclasses of the cases below, but not convertible.
        case trl.StackedComposite() | trl.MultiCategorical():
            pass

        case trl.Composite():
            return tdict_tspec({str(key): trl_tspec(val) for key, val in spec.items()})

        case trl.Unbounded():
            return sized(item())

        case trl.Bounded():
            lows = spec.low.unique().tolist()
            highs = spec.high.unique().tolist()

            # A tspec has 1 bound for all elements.
            if len(lows) == len(highs) == 1:
                return sized(item() & range_tspec(lows[0], highs[0]))

        case trl.Categorical(mask=None):
            return sized(item() & range_tspec(0, spec.n - 1))

    raise NotImplementedError(f"Cannot convert {spec=}.")
