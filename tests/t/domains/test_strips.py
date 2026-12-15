# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest

from aioway.t import (
    AxisOrdering,
    ItemDomain,
    SeqDomain,
    dict_domain,
    float_range_domain,
    int_range_domain,
    padded_set_domain,
    sized_domain,
    strip_refine,
    tdict_domain,
    tuple_domain,
)

F = float_range_domain(0, 1)
I = int_range_domain(0, 9)
T = ItemDomain()

CASES = [
    (F, T),
    (sized_domain(3, 4, inner=F), sized_domain(-1, -1)),
    (F & I, T & T),
    (F | I, T | T),
    (~F, ~T),
    (tuple_domain(F, I), tuple_domain(T, T)),
    (dict_domain({"a": F}, {"b": I}), dict_domain({"a": T}, {"b": T})),
    (tdict_domain({"a": F}), tdict_domain({"a": T})),
    (padded_set_domain(F, 5), padded_set_domain(T)),
    (
        SeqDomain(F, ordering=AxisOrdering.SPATIAL),
        SeqDomain(T, ordering=AxisOrdering.SPATIAL),
    ),
]


@pytest.mark.parametrize("domain, want", CASES)
def test_strip(domain, want):
    assert strip_refine(domain) == want


@pytest.mark.parametrize("domain, _", CASES)
def test_idem(domain, _):
    once = strip_refine(domain)
    assert strip_refine(once) == once


@pytest.mark.parametrize("val", [T, AxisOrdering.PLAIN, 3, "a"])
def test_leaf(val):
    assert strip_refine(val) == val
