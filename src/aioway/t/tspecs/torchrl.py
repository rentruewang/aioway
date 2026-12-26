# Copyright (c) AIoWay Authors - All Rights Reserved

"Torchrl `TensorSpec` -> `TSpec`."

lazy from torchrl import data as trl

from .core import AndTSpec, LowerTSpec, TensorTSpec, TSpec, UpperTSpec
from .utils import dtype_tspec, sized_tspec, tdict_tspec

__all__ = ["trl_tspec"]


def trl_tspec(spec: trl.TensorSpec, /) -> TSpec:
    "Convert a torchrl spec. Raises `NotImplementedError` if a `TSpec` can't express it."

    leaf = lambda *bounds: sized_tspec(
        *spec.shape,
        inner=AndTSpec((TensorTSpec(), dtype_tspec(spec.dtype), *bounds)),
    )

    match spec:
        # Subclasses of the cases below, but not convertible.
        case trl.StackedComposite() | trl.MultiCategorical() | trl.Binary():
            pass

        case trl.Composite():
            return tdict_tspec({str(key): trl_tspec(val) for key, val in spec.items()})

        case trl.Unbounded():
            return leaf()

        case trl.Bounded():
            lows = spec.low.unique().tolist()
            highs = spec.high.unique().tolist()

            # A tspec has 1 bound for all elements.
            if len(lows) == len(highs) == 1:
                return leaf(LowerTSpec(lows[0]), UpperTSpec(highs[0]))

        case trl.Categorical(mask=None):
            return leaf(LowerTSpec(0), UpperTSpec(spec.n - 1))

    raise NotImplementedError(f"Cannot convert {spec=}.")
