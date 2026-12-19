# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest

from aioway.t import (
    AxisOrdering,
    ItemTSpec,
    SeqTSpec,
    dict_tspec,
    float_range_tspec,
    int_range_tspec,
    padded_set_tspec,
    sized_tspec,
    strip_refine,
    tdict_tspec,
    tuple_tspec,
)

F = float_range_tspec(0, 1)
I = int_range_tspec(0, 9)
T = ItemTSpec()

CASES = [
    (F, T),
    (sized_tspec(3, 4, inner=F), sized_tspec(-1, -1)),
    (F & I, T & T),
    (F | I, T | T),
    (~F, ~T),
    (tuple_tspec(F, I), tuple_tspec(T, T)),
    (dict_tspec({"a": F}, {"b": I}), dict_tspec({"a": T}, {"b": T})),
    (tdict_tspec({"a": F}), tdict_tspec({"a": T})),
    (padded_set_tspec(F, 5), padded_set_tspec(T)),
    (
        SeqTSpec(F, ordering=AxisOrdering.SPATIAL),
        SeqTSpec(T, ordering=AxisOrdering.SPATIAL),
    ),
]


@pytest.mark.parametrize("tspec, want", CASES)
def test_strip(tspec, want):
    assert strip_refine(tspec) == want


@pytest.mark.parametrize("tspec, _", CASES)
def test_idem(tspec, _):
    once = strip_refine(tspec)
    assert strip_refine(once) == once


@pytest.mark.parametrize("val", [T, AxisOrdering.PLAIN, 3, "a"])
def test_leaf(val):
    assert strip_refine(val) == val
