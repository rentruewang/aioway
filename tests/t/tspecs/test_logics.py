# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.t import (
    AndTSpec,
    AnyTSpec,
    NotNullTSpec,
    OrTSpec,
    TreeTSpec,
    UnitTSpec,
    cnf,
    int_range_tspec,
)

LOW = int_range_tspec(0, 1)
HIGH = int_range_tspec(5, 6)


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
    assert (x in (LOW & int_range_tspec(1, 3))) == ok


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
    assert (LOW | HIGH | LOW) == OrTSpec((LOW, HIGH, LOW))
    assert (LOW & HIGH & LOW) == AndTSpec((LOW, HIGH, LOW))


def test_flat_nested():
    deep = OrTSpec((LOW, OrTSpec((HIGH, OrTSpec((LOW,))))))
    assert (deep | HIGH) == OrTSpec((LOW, HIGH, LOW, HIGH))
    assert (HIGH | deep) == OrTSpec((HIGH, LOW, HIGH, LOW))


def test_flat_mixed():
    # Only same op flattens.
    assert ((LOW & HIGH) | LOW) == OrTSpec((AndTSpec((LOW, HIGH)), LOW))
    assert ((LOW | HIGH) & LOW) == AndTSpec((OrTSpec((LOW, HIGH)), LOW))


A, B, C = AnyTSpec(), NotNullTSpec(), UnitTSpec()


@pytest.mark.parametrize(
    "tspec, want",
    [
        (A, (A,)),
        (~A, (~A,)),
        (A & B, (A, B)),
        (A | B, (A | B,)),
        ((A & B) | C, (A | C, B | C)),
        ((A & B) | (A & C), (A, B | C)),
        (A & (A | B), (A,)),
        (~(A & B), (~A | ~B,)),
        (~(A | B), (~A, ~B)),
        (~~A, (A,)),
        (TreeTSpec(A & B), (TreeTSpec(A & B),)),  # Not a logic tspec.
    ],
)
def test_cnf(tspec, want):
    assert cnf(tspec) == want


@pytest.mark.parametrize(
    "tspec, want",
    [
        (B, B),
        (A & B, B),
        ((A & B) | (B & C), B),
        (A | B, None),
        (~B, None),
    ],
)
def test_extract(tspec, want):
    assert tspec.extract(NotNullTSpec) == want
