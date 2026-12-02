# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway.t import (
    AnyDomain,
    AxisOrdering,
    FloatTensorDomain,
    IntTensorDomain,
    PairDomain,
    ScoreTensorDomain,
    TDictDomain,
    TensorDomain,
    TListDomain,
    TNodeDomain,
    TSetDomain,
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
        lambda: TDictDomain.from_mapping(
            {"x": FloatTensorDomain(), "y": sized_image(3, 4, 5)}
        ),
        lambda: TListDomain(FloatTensorDomain(), AxisOrdering.TEMPORAL),
        lambda: TSetDomain(FloatTensorDomain()),
        lambda: TNodeDomain(TDictDomain.from_mapping({"x": FloatTensorDomain()})),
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
