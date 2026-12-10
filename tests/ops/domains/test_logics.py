# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.ops import (
    AndDomain,
    AnyDomain,
    OrDomain,
    float_tensor_domain,
    int_range_domain,
    int_tensor_domain,
)

LOW = int_range_domain(0, 1)
HIGH = int_range_domain(5, 6)


@pytest.mark.parametrize(
    "x, ok",
    [
        (torch.tensor([0, 1]), True),
        (torch.tensor([5, 6]), True),
        (torch.tensor([3]), False),
        (torch.tensor([0, 5]), False),
        (torch.tensor([0.5]), False),
    ],
)
def test_or(x: torch.Tensor, ok: bool):
    assert (x in (LOW | HIGH)) == ok


@pytest.mark.parametrize(
    "x, ok",
    [
        (torch.tensor([1]), True),
        (torch.tensor([0]), False),
        (torch.tensor([2]), False),
    ],
)
def test_and(x: torch.Tensor, ok: bool):
    assert (x in (LOW & int_range_domain(1, 3))) == ok


@pytest.mark.parametrize(
    "x, ok",
    [
        (torch.tensor([3]), True),
        (torch.tensor([0, 1]), False),
        ("abc", False),
    ],
)
def test_not(x, ok: bool):
    assert (x in ~LOW) == ok


def test_flat():
    assert (LOW | HIGH | LOW) == OrDomain((LOW, HIGH, LOW))
    assert (LOW & HIGH & LOW) == AndDomain((LOW, HIGH, LOW))


def test_flat_nested():
    deep = OrDomain((LOW, OrDomain((HIGH, OrDomain((LOW,))))))
    assert (deep | HIGH) == OrDomain((LOW, HIGH, LOW, HIGH))
    assert (HIGH | deep) == OrDomain((HIGH, LOW, HIGH, LOW))


def test_flat_mixed():
    # Only same op flattens.
    assert ((LOW & HIGH) | LOW) == OrDomain((AndDomain((LOW, HIGH)), LOW))
    assert ((LOW | HIGH) & LOW) == AndDomain((OrDomain((LOW, HIGH)), LOW))


def test_sub_not():
    assert (~int_tensor_domain()).is_sub(~LOW)
    assert not (~LOW).is_sub(~int_tensor_domain())
    assert (~LOW).is_sub(AnyDomain())


def test_sub():
    assert (LOW | HIGH).is_sub(int_tensor_domain())
    assert not (LOW | float_tensor_domain()).is_sub(int_tensor_domain())
    assert (LOW & float_tensor_domain()).is_sub(LOW)
