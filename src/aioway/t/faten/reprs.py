# Copyright (c) AIoWay Authors - All Rights Reserved

"`FATEN_REPR`, the repr of each `Faten`."

from aioway._utils import render_fcall

from .faten import Faten, unpack_faten
from .muxes import FatenMux

__all__ = ["FATEN_REPR"]

FATEN_REPR: FatenMux[str] = FatenMux("repr")


# Defaults ====


@FATEN_REPR.default
def _default_repr(faten: Faten) -> str:
    op, args, kwargs = unpack_faten(faten)
    return render_fcall(op.name(), *args, **kwargs)
