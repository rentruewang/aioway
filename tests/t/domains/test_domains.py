# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway.t import (
    AnyDomain,
    AxisOrdering,
    SeqDomain,
    SetDomain,
    TreeDomain,
    dict_of,
    float_tensor,
    int_range,
    int_tensor,
    pair_of,
    sized_image,
    tensor,
    video,
)

# Hashing ====


@pytest.fixture(
    params=[
        lambda: AnyDomain(),
        lambda: tensor(),
        lambda: float_tensor(),
        lambda: int_range(0, 9),
        lambda: sized_image(3, 4, 5),
        lambda: video(),
        lambda: pair_of(float_tensor(), int_tensor()),
        lambda: dict_of({"x": float_tensor(), "y": sized_image(3, 4, 5)}),
        lambda: SeqDomain(float_tensor(), ordering=AxisOrdering.TEMPORAL),
        lambda: SetDomain(float_tensor()),
        lambda: TreeDomain(dict_of({"x": float_tensor()})),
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
