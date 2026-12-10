# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ops import (
    boxes_domain,
    dist_domain,
    dists_domain,
    grid_domain,
    image_domain,
    padded_set_domain,
    sized_video_domain,
    spectrogram_domain,
    tensor_domain,
    tokens_domain,
    wave_domain,
)


@pytest.mark.parametrize(
    "domain, ok, bad",
    [
        (wave_domain(16000), torch.rand(8), torch.arange(8)),
        (spectrogram_domain(80, 16000), torch.rand(80, 5), torch.rand(40, 5)),
        (grid_domain(), torch.rand(4, 5), torch.rand(4)),
        (image_domain(), torch.rand(3, 4, 5), torch.rand(4)),
        (
            sized_video_domain(2, 3, 4, 5),
            torch.rand(2, 3, 4, 5),
            torch.rand(2, 3, 4, 6),
        ),
        (boxes_domain(), torch.rand(4), torch.rand(5)),
        (tokens_domain(10), torch.tensor([0, 9]), torch.tensor([0, 10])),
        (dist_domain(3), torch.rand(3), torch.rand(4)),
        (dists_domain(3), torch.rand(5, 3), torch.rand(5, 4)),
        (padded_set_domain(tensor_domain(), 5), torch.rand(5), torch.rand(4)),
    ],
)
def test_builder(domain, ok, bad):
    assert ok in domain
    assert bad not in domain


def test_rates():
    assert not wave_domain(16000).is_sub(wave_domain(8000))
    assert not wave_domain(8000).is_sub(wave_domain(16000))
