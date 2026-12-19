# Copyright (c) AIoWay Authors - All Rights Reserved

"Audio tspecs: waves, spectrograms."

from .core import AxisOrdering, LengthRefine, Refine, Refines, SeqTSpec
from .utils import float_tensor_tspec, seq

__all__ = ["AudioRefine", "wave_tspec", "spectrogram_tspec"]


class AudioRefine(Refine):
    "Audio sampled at `sample_rate` Hz. Different rates are different tspecs."

    sample_rate: int


def wave_tspec(sample_rate: int) -> SeqTSpec:
    "Mono audio sampled at `sample_rate` Hz, `Temporal[float]`, `[S]`."

    return SeqTSpec(
        float_tensor_tspec(),
        ordering=AxisOrdering.TEMPORAL,
        refine=Refines.of(AudioRefine(sample_rate=sample_rate)),
    )


def spectrogram_tspec(bins: int, sample_rate: int) -> SeqTSpec:
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. Whisper's log-mel."

    frames = seq(float_tensor_tspec(), AxisOrdering.TEMPORAL)
    return SeqTSpec(
        frames,
        ordering=AxisOrdering.SPATIAL,
        refine=Refines.of(
            LengthRefine(length=bins), AudioRefine(sample_rate=sample_rate)
        ),
    )
