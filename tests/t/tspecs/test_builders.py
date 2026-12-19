# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.t import (
    boxes_tspec,
    dist_tspec,
    dists_tspec,
    grid_tspec,
    image_tspec,
    padded_set_tspec,
    sized_video_tspec,
    spectrogram_tspec,
    tensor_tspec,
    tokens_tspec,
    wave_tspec,
)


@pytest.mark.parametrize(
    "tspec, ok, bad",
    [
        (wave_tspec(16000), torch.rand(8), torch.arange(8)),
        (spectrogram_tspec(80, 16000), torch.rand(80, 5), torch.rand(40, 5)),
        (grid_tspec(), torch.rand(4, 5), torch.rand(4)),
        (image_tspec(), torch.rand(3, 4, 5), torch.rand(4)),
        (
            sized_video_tspec(2, 3, 4, 5),
            torch.rand(2, 3, 4, 5),
            torch.rand(2, 3, 4, 6),
        ),
        (boxes_tspec(), torch.rand(4), torch.rand(5)),
        (tokens_tspec(10), torch.tensor([0, 9]), torch.tensor([0, 10])),
        (dist_tspec(3), torch.rand(3), torch.rand(4)),
        (dists_tspec(3), torch.rand(5, 3), torch.rand(5, 4)),
        (padded_set_tspec(tensor_tspec(), 5), torch.rand(5), torch.rand(4)),
    ],
)
def test_builder(tspec, ok, bad):
    assert ok in tspec
    assert bad not in tspec


def test_rates():
    assert not wave_tspec(16000).is_sub(wave_tspec(8000))
    assert not wave_tspec(8000).is_sub(wave_tspec(16000))
