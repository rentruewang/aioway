# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway.t import (
    AnyTSpec,
    AxisOrdering,
    SetTSpec,
    TreeTSpec,
    float_tensor_tspec,
    int_range_tspec,
    int_tensor_tspec,
    pair_tspec,
    sized_image_tspec,
    tdict_tspec,
    tensor_tspec,
    video_tspec,
)
from aioway.t.tspecs.utils import seq

# Hashing ====


@pytest.fixture(
    params=[
        lambda: AnyTSpec(),
        lambda: tensor_tspec(),
        lambda: float_tensor_tspec(),
        lambda: int_range_tspec(0, 9),
        lambda: sized_image_tspec(3, 4, 5),
        lambda: video_tspec(),
        lambda: pair_tspec(float_tensor_tspec(), int_tensor_tspec()),
        lambda: tdict_tspec(
            {"x": float_tensor_tspec(), "y": sized_image_tspec(3, 4, 5)}
        ),
        lambda: seq(float_tensor_tspec(), AxisOrdering.TEMPORAL),
        lambda: SetTSpec(float_tensor_tspec()),
        lambda: TreeTSpec(tdict_tspec({"x": float_tensor_tspec()})),
    ]
)
def make_tspec(request) -> typing.Callable[[], typing.Any]:
    "Builds a new, equal tspec on every call."

    return request.param


def test_equal_tspecs_hash_equal(make_tspec):
    left, right = make_tspec(), make_tspec()

    assert left is not right
    assert left == right
    assert hash(left) == hash(right)
    assert len({left, right}) == 1
