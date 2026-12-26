# Copyright (c) AIoWay Authors - All Rights Reserved

"Torchrl `TensorSpec` -> `TSpec`."

lazy from torchrl import data as trl

from .core import AndTSpec, LowerTSpec, TensorTSpec, TSpec, UpperTSpec
from .utils import dtype_tspec, sized_tspec, tdict_tspec

__all__ = ["trl_tspec"]


def trl_tspec(spec: trl.TensorSpec, /) -> TSpec:
    "Convert a torchrl spec. Raises `NotImplementedError` if a `TSpec` can't express it."

    # Exact types, as e.g. `Binary` is a `Categorical`, `StackedComposite` is a `Composite`.
    if type(spec) is trl.Composite:
        return tdict_tspec({str(key): trl_tspec(val) for key, val in spec.items()})

    bounds: tuple[TSpec, ...] = ()

    if isinstance(spec, trl.Bounded):
        lows = spec.low.unique().tolist()
        highs = spec.high.unique().tolist()

        if len(lows) != 1 or len(highs) != 1:
            raise NotImplementedError(f"Bounds differ per element: {spec=}.")

        bounds = LowerTSpec(lows[0]), UpperTSpec(highs[0])

    elif type(spec) is trl.Categorical and spec.mask is None:
        bounds = LowerTSpec(0), UpperTSpec(spec.n - 1)

    elif not isinstance(spec, trl.Unbounded):
        raise NotImplementedError(f"Cannot convert {spec=}.")

    item = AndTSpec((TensorTSpec(), dtype_tspec(spec.dtype), *bounds))
    return sized_tspec(*spec.shape, inner=item)
