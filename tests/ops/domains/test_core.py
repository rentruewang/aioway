# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.ops import Fields, Refine, Refines, TypeReq
from aioway.t.cols import TNode, TSet
from aioway.ops.domains.core import (
    AnyDomain,
    AxisOrdering,
    DictDomain,
    DTypeRefine,
    ItemDomain,
    LengthRefine,
    RangeRefine,
    SeqDomain,
    SetDomain,
    StructDomain,
    TreeDomain,
)

T, S, P = AxisOrdering.TEMPORAL, AxisOrdering.SPATIAL, AxisOrdering.PLAIN


def refines(length=-1, *more):
    return Refines.of(*([LengthRefine(length=length)] if length != -1 else []), *more)


def seq(inner=ItemDomain(), length=-1, ordering=P, *more):
    return SeqDomain(inner, ordering=ordering, refine=refines(length, *more))


def sset(inner=ItemDomain(), length=-1):
    return SetDomain(inner, refine=refines(length))


INT = ItemDomain(refine=Refines.of(DTypeRefine(family="int")))
FLOAT = ItemDomain(refine=Refines.of(DTypeRefine(family="float")))


def grid(*shape):
    d = ItemDomain()
    for n in reversed(shape):
        d = seq(d, n, S)
    return d


class Leaf(TNode):
    def children(self):
        return []


class TestItem:
    def test_any_shape(self):
        assert torch.zeros(2, 3) in ItemDomain()

    def test_dtype(self):
        assert torch.zeros(2) in FLOAT
        assert torch.zeros(2) not in INT

    def test_sub(self):
        assert INT.is_sub(ItemDomain())
        assert not ItemDomain().is_sub(INT)

    def test_range(self):
        d = ItemDomain(
            refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=0, high=9))
        )
        assert torch.tensor([0, 9]) in d
        assert torch.tensor([10]) not in d
        assert d.is_sub(ItemDomain())
        assert d.is_sub(INT)
        assert not INT.is_sub(d)


class TestDict:
    def test_fields(self):
        d = DictDomain.from_mapping({"a": ItemDomain()})
        assert td.TensorDict(a=torch.zeros(2), b=torch.zeros(2)) in d
        assert td.TensorDict(b=torch.zeros(2)) not in d

    def test_width(self):
        wide = DictDomain.from_mapping({"a": ItemDomain(), "b": ItemDomain()})
        narrow = DictDomain.from_mapping({"a": ItemDomain()})
        assert wide.is_sub(narrow)
        assert not narrow.is_sub(wide)

    def test_vs_struct(self):
        s = StructDomain(Fields(frozendict(data=ItemDomain())), cls=TypeReq(Leaf))
        d = DictDomain.from_mapping({"data": ItemDomain()})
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
        row = DictDomain.from_mapping({"a": ItemDomain()})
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
        assert grid(3, 5).is_sub(ItemDomain())

    def test_len_any(self):
        assert seq(length=3).is_sub(seq())
        assert not seq().is_sub(seq(length=3))

    def test_ordering(self):
        assert seq(ordering=T).is_sub(seq(ordering=S))
        assert seq(ordering=S).is_sub(seq(ordering=P))
        assert not seq(ordering=S).is_sub(seq(ordering=T))

    def test_inner_sub(self):
        assert seq(INT).is_sub(seq(ItemDomain()))
        assert not seq(ItemDomain()).is_sub(seq(INT))


class TestSet:
    def test_tset(self):
        s = TSet([torch.zeros(2), torch.ones(2)])
        assert s in sset(ItemDomain(), 2)
        assert s not in sset(ItemDomain(), 3)

    def test_padded(self):
        assert torch.zeros(4, 2) in sset(length=2)


class TestTree:
    def test_data(self):
        node = Leaf(
            data=td.TensorDict(a=torch.zeros(4), batch_size=[4]), batch_size=[4]
        )
        assert node in TreeDomain(DictDomain.from_mapping({"a": ItemDomain()}))
        assert node not in TreeDomain(DictDomain.from_mapping({"b": ItemDomain()}))


class TestKinds:
    def test_no_cross(self):
        assert not seq(length=3).is_sub(sset(length=3))
        assert not sset(length=3).is_sub(seq(length=3))

    def test_any_top(self):
        assert seq().is_sub(AnyDomain())
        assert TreeDomain().is_sub(AnyDomain())

    @pytest.mark.parametrize(
        "d", [seq(length=3), SetDomain(), TreeDomain(), ItemDomain()]
    )
    def test_sub_self(self, d):
        assert d.is_sub(d)


class Rate(Refine):
    rate: int


class TestRefine:
    def test_sub(self):
        assert seq(ItemDomain(), -1, P, Rate(rate=16)).is_sub(seq())
        assert not seq().is_sub(seq(ItemDomain(), -1, P, Rate(rate=16)))

    def test_value(self):
        assert not seq(ItemDomain(), -1, P, Rate(rate=16)).is_sub(
            seq(ItemDomain(), -1, P, Rate(rate=8))
        )
