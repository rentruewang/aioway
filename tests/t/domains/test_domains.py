# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway.t import (
    AnyDomain,
    FloatTensorDomain,
    IntTensorDomain,
    PairDomain,
    ScoreTensorDomain,
    TDictDomain,
    TensorDomain,
    sized_image,
    video,
)


# Hashing ====


@pytest.fixture(
    params=[
        lambda: AnyDomain(),
        lambda: TensorDomain(),
        lambda: FloatTensorDomain(),
        lambda: ScoreTensorDomain(),
        lambda: sized_image(3, 4, 5),
        lambda: video(),
        lambda: PairDomain(FloatTensorDomain(), IntTensorDomain()),
        lambda: TDictDomain({"x": FloatTensorDomain(), "y": sized_image(3, 4, 5)}),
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
