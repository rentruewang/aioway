# Copyright (c) AIoWay Authors - All Rights Reserved

"Audio domains: waves, spectrograms."

from .core import AxisOrdering, LengthRefine, Refine, Refines, SeqDomain
from .utils import float_tensor_domain, seq

__all__ = ["AudioRefine", "wave_domain", "spectrogram_domain"]


class AudioRefine(Refine):
    "Audio sampled at `sample_rate` Hz. Different rates are different domains."

    sample_rate: int


def wave_domain(sample_rate: int) -> SeqDomain:
    "Mono audio sampled at `sample_rate` Hz, `Temporal[float]`, `[S]`."

    return SeqDomain(
        float_tensor_domain(),
        ordering=AxisOrdering.TEMPORAL,
        refine=Refines.of(AudioRefine(sample_rate=sample_rate)),
    )


def spectrogram_domain(bins: int, sample_rate: int) -> SeqDomain:
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. Whisper's log-mel."

    frames = seq(float_tensor_domain(), AxisOrdering.TEMPORAL)
    return SeqDomain(
        frames,
        ordering=AxisOrdering.SPATIAL,
        refine=Refines.of(
            LengthRefine(length=bins), AudioRefine(sample_rate=sample_rate)
        ),
    )
