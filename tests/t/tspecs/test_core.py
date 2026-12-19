# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.t import (
    AnyTSpec,
    AxisOrdering,
    DTypeRefine,
    Fields,
    ItemTSpec,
    LengthRefine,
    RangeRefine,
    Refine,
    Refines,
    SeqTSpec,
    SetTSpec,
    TClassTSpec,
    TDictTSpec,
    TNode,
    TreeTSpec,
    TSet,
    TypeReq,
)

T, S, P = AxisOrdering.TEMPORAL, AxisOrdering.SPATIAL, AxisOrdering.PLAIN


def refines(length=-1, *more):
    return Refines.of(*([LengthRefine(length=length)] if length != -1 else []), *more)


def seq(inner=ItemTSpec(), length=-1, ordering=P, *more):
    return SeqTSpec(inner, ordering=ordering, refine=refines(length, *more))


def sset(inner=ItemTSpec(), length=-1):
    return SetTSpec(inner, refine=refines(length))


INT = ItemTSpec(refine=Refines.of(DTypeRefine(family="int")))
FLOAT = ItemTSpec(refine=Refines.of(DTypeRefine(family="float")))


def grid(*shape):
    d = ItemTSpec()
    for n in reversed(shape):
        d = seq(d, n, S)
    return d


class Leaf(TNode):
    def children(self):
        return []


class TestItem:
    def test_any_shape(self):
        assert torch.zeros(2, 3) in ItemTSpec()

    def test_dtype(self):
        assert torch.zeros(2) in FLOAT
        assert torch.zeros(2) not in INT

    def test_sub(self):
        assert INT.is_sub(ItemTSpec())
        assert not ItemTSpec().is_sub(INT)

    def test_range(self):
        d = ItemTSpec(
            refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=0, high=9))
        )
        assert torch.tensor([0, 9]) in d
        assert torch.tensor([10]) not in d
        assert d.is_sub(ItemTSpec())
        assert d.is_sub(INT)
        assert not INT.is_sub(d)


class TestDict:
    def test_fields(self):
        d = TDictTSpec.from_mapping({"a": ItemTSpec()})
        assert td.TensorDict(a=torch.zeros(2), b=torch.zeros(2)) in d
        assert td.TensorDict(b=torch.zeros(2)) not in d

    def test_width(self):
        wide = TDictTSpec.from_mapping({"a": ItemTSpec(), "b": ItemTSpec()})
        narrow = TDictTSpec.from_mapping({"a": ItemTSpec()})
        assert wide.is_sub(narrow)
        assert not narrow.is_sub(wide)

    def test_vs_struct(self):
        s = TClassTSpec(Fields(frozendict(data=ItemTSpec())), cls=TypeReq(Leaf))
        d = TDictTSpec.from_mapping({"data": ItemTSpec()})
        assert not s.is_sub(d)
        assert not d.is_sub(s)


class TestSeq:
    def test_length(self):
        assert torch.zeros(3) in seq(length=3)
        assert torch.zeros(4) not in seq(length=3)

    def test_recursive(self):
        assert torch.zeros(3, 5) in grid(3, 5)
        assert torch.zeros(3, 4) not in grid(3, 5)

    def test_batch(self):
        assert torch.zeros(2, 3, 5) in grid(3, 5)

    def test_tdict(self):
        row = TDictTSpec.from_mapping({"a": ItemTSpec()})
        assert td.TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]) in seq(
            row, length=3
        )
        assert td.TensorDict(a=torch.zeros(2, 4), batch_size=[2, 4]) not in seq(
            row, length=3
        )

    def test_leak(self):
        assert grid(2, 3, 5).is_sub(grid(3, 5))
        assert not grid(3, 5).is_sub(grid(2, 3, 5))

    def test_leak_item(self):
        assert grid(3, 5).is_sub(ItemTSpec())

    def test_len_any(self):
        assert seq(length=3).is_sub(seq())
        assert not seq().is_sub(seq(length=3))

    def test_ordering(self):
        assert seq(ordering=T).is_sub(seq(ordering=S))
        assert seq(ordering=S).is_sub(seq(ordering=P))
        assert not seq(ordering=S).is_sub(seq(ordering=T))

    def test_inner_sub(self):
        assert seq(INT).is_sub(seq(ItemTSpec()))
        assert not seq(ItemTSpec()).is_sub(seq(INT))


class TestSet:
    def test_tset(self):
        s = TSet([torch.zeros(2), torch.ones(2)])
        assert s in sset(ItemTSpec(), 2)
        assert s not in sset(ItemTSpec(), 3)

    def test_padded(self):
        assert torch.zeros(4, 2) in sset(length=2)


class TestTree:
    def test_data(self):
        node = Leaf(
            data=td.TensorDict(a=torch.zeros(4), batch_size=[4]), batch_size=[4]
        )
        assert node in TreeTSpec(TDictTSpec.from_mapping({"a": ItemTSpec()}))
        assert node not in TreeTSpec(TDictTSpec.from_mapping({"b": ItemTSpec()}))


class TestKinds:
    def test_no_cross(self):
        assert not seq(length=3).is_sub(sset(length=3))
        assert not sset(length=3).is_sub(seq(length=3))

    def test_any_top(self):
        assert seq().is_sub(AnyTSpec())
        assert TreeTSpec().is_sub(AnyTSpec())

    @pytest.mark.parametrize(
        "d", [seq(length=3), SetTSpec(), TreeTSpec(), ItemTSpec()]
    )
    def test_sub_self(self, d):
        assert d.is_sub(d)


class Rate(Refine):
    rate: int


class TestRefine:
    def test_sub(self):
        assert seq(ItemTSpec(), -1, P, Rate(rate=16)).is_sub(seq())
        assert not seq().is_sub(seq(ItemTSpec(), -1, P, Rate(rate=16)))

    def test_value(self):
        assert not seq(ItemTSpec(), -1, P, Rate(rate=16)).is_sub(
            seq(ItemTSpec(), -1, P, Rate(rate=8))
        )
