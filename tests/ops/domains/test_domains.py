# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway.ops import (
    AnyDomain,
    AxisOrdering,
    SeqDomain,
    SetDomain,
    TreeDomain,
    float_tensor_domain,
    int_range_domain,
    int_tensor_domain,
    pair_domain,
    sized_image_domain,
    tdict_domain,
    tensor_domain,
    video_domain,
)

# Hashing ====


@pytest.fixture(
    params=[
        lambda: AnyDomain(),
        lambda: tensor_domain(),
        lambda: float_tensor_domain(),
        lambda: int_range_domain(0, 9),
        lambda: sized_image_domain(3, 4, 5),
        lambda: video_domain(),
        lambda: pair_domain(float_tensor_domain(), int_tensor_domain()),
        lambda: tdict_domain(
            {"x": float_tensor_domain(), "y": sized_image_domain(3, 4, 5)}
        ),
        lambda: SeqDomain(float_tensor_domain(), ordering=AxisOrdering.TEMPORAL),
        lambda: SetDomain(float_tensor_domain()),
        lambda: TreeDomain(tdict_domain({"x": float_tensor_domain()})),
    ]
)
def make_domain(request) -> typing.Callable[[], typing.Any]:
    "Builds a new, equal domain on every call."

    return request.param


def test_equal_domains_hash_equal(make_domain):
    left, right = make_domain(), make_domain()

    assert left is not right
    assert left == right
    assert hash(left) == hash(right)
    assert len({left, right}) == 1
