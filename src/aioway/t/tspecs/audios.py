# Copyright (c) AIoWay Authors - All Rights Reserved

"Audio tspecs: waves, spectrograms."

from .seqs import AxisOrdering
from .tspecs import TSpec
from .utils import float_tensor_tspec, seq

__all__ = ["SampleRateTSpec", "wave_tspec", "spectrogram_tspec"]


class SampleRateTSpec(TSpec):
    "Audio sampled at `sample_rate` Hz. Different rates are different tspecs."

    sample_rate: int

    def is_in(self, obj, /) -> bool:
        # The value can't show it.
        return True


def wave_tspec(sample_rate: int) -> TSpec:
    "Mono audio sampled at `sample_rate` Hz, `Temporal[float]`, `[S]`."

    wave = seq(float_tensor_tspec(), AxisOrdering.TEMPORAL)
    return wave & SampleRateTSpec(sample_rate)


def spectrogram_tspec(bins: int, sample_rate: int) -> TSpec:
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. Whisper's log-mel."

    frames = seq(float_tensor_tspec(), AxisOrdering.TEMPORAL)
    return seq(frames, AxisOrdering.SPATIAL, bins) & SampleRateTSpec(sample_rate)
