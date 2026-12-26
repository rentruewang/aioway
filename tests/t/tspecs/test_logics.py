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
    equivalent,
    extract,
    implies,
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


# Not `LOW` and `HIGH`, they are `&`s themselves.
def test_flat():
    assert (A | B | A) == OrTSpec((A, B, A))
    assert (A & B & A) == AndTSpec((A, B, A))


def test_flat_nested():
    deep = OrTSpec((A, OrTSpec((B, OrTSpec((A,))))))
    assert (deep | B) == OrTSpec((A, B, A, B))
    assert (B | deep) == OrTSpec((B, A, B, A))


def test_flat_mixed():
    # Only same op flattens.
    assert ((A & B) | A) == OrTSpec((AndTSpec((A, B)), A))
    assert ((A | B) & A) == AndTSpec((OrTSpec((A, B)), A))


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
    "left, right, want",
    [
        (A & (B & C), (A & B) & C, True),
        (A & (B | C), (A & B) | (A & C), True),
        (A | (B & C), (A | B) & (A | C), True),
        (~(A & B), ~A | ~B, True),
        (A & (A | B), A, True),
        (A & B, A, False),
        (A & B, A | B, False),
        (A & B, B & A, False),  # Ordered, see `equivalent`.
    ],
)
def test_cnf_eq(left, right, want):
    assert (cnf(left) == cnf(right)) == want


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
    assert extract(tspec, NotNullTSpec) == want


@pytest.mark.parametrize(
    "tspec, needs, want",
    [
        (A & B, A, True),
        (A, A & B, False),
        (A, A | B, True),
        (A | B, A, False),
        (A & B, B & A, True),
        (A | B, B | A, True),
    ],
)
def test_implies(tspec, needs, want):
    assert implies(tspec, needs) == want


def test_equivalent():
    assert equivalent(A & (B | C), (C | B) & A)
    assert not equivalent(A & B, A)
