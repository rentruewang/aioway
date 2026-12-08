# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.t import Fields, Refine, Refines, TypeWrap
from aioway.t.cols import TNode, TSet
from aioway.t.domains.core import (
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


# Items ====


def test_item_any_shape():
    assert torch.zeros(2, 3) in ItemDomain()


def test_item_dtype():
    assert torch.zeros(2) in FLOAT
    assert torch.zeros(2) not in INT


def test_item_sub():
    assert INT.is_sub(ItemDomain())
    assert not ItemDomain().is_sub(INT)


def test_dict_fields():
    d = DictDomain.from_mapping({"a": ItemDomain()})
    assert td.TensorDict(a=torch.zeros(2), b=torch.zeros(2)) in d
    assert td.TensorDict(b=torch.zeros(2)) not in d


def test_dict_width():
    wide = DictDomain.from_mapping({"a": ItemDomain(), "b": ItemDomain()})
    narrow = DictDomain.from_mapping({"a": ItemDomain()})
    assert wide.is_sub(narrow)
    assert not narrow.is_sub(wide)


def test_struct_vs_dict():
    s = StructDomain(Fields(frozendict(data=ItemDomain())), cls=TypeWrap(Leaf))
    d = DictDomain.from_mapping({"data": ItemDomain()})
    assert not s.is_sub(d)
    assert not d.is_sub(s)


# Seqs ====


def test_seq_length():
    assert torch.zeros(3) in seq(length=3)
    assert torch.zeros(4) not in seq(length=3)


def test_seq_recursive():
    assert torch.zeros(3, 5) in grid(3, 5)
    assert torch.zeros(3, 4) not in grid(3, 5)


def test_seq_batch():
    assert torch.zeros(2, 3, 5) in grid(3, 5)


def test_seq_tdict():
    row = DictDomain.from_mapping({"a": ItemDomain()})
    assert td.TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]) in seq(row, length=3)
    assert td.TensorDict(a=torch.zeros(2, 4), batch_size=[2, 4]) not in seq(
        row, length=3
    )


def test_leak():
    assert grid(2, 3, 5).is_sub(grid(3, 5))
    assert not grid(3, 5).is_sub(grid(2, 3, 5))


def test_leak_item():
    assert grid(3, 5).is_sub(ItemDomain())


def test_seq_len_any():
    assert seq(length=3).is_sub(seq())
    assert not seq().is_sub(seq(length=3))


def test_ordering():
    assert seq(ordering=T).is_sub(seq(ordering=S))
    assert seq(ordering=S).is_sub(seq(ordering=P))
    assert not seq(ordering=S).is_sub(seq(ordering=T))


def test_inner_sub():
    assert seq(INT).is_sub(seq(ItemDomain()))
    assert not seq(ItemDomain()).is_sub(seq(INT))


# Families ====


def test_no_cross_family():
    assert not seq(length=3).is_sub(sset(length=3))
    assert not sset(length=3).is_sub(seq(length=3))


def test_any_top():
    assert seq().is_sub(AnyDomain())
    assert TreeDomain().is_sub(AnyDomain())


# Sets / trees ====


def test_set_tset():
    s = TSet([torch.zeros(2), torch.ones(2)])
    assert s in sset(ItemDomain(), 2)
    assert s not in sset(ItemDomain(), 3)


def test_set_padded():
    assert torch.zeros(4, 2) in sset(length=2)


def test_tree():
    node = Leaf(data=td.TensorDict(a=torch.zeros(4), batch_size=[4]), batch_size=[4])
    assert node in TreeDomain(DictDomain.from_mapping({"a": ItemDomain()}))
    assert node not in TreeDomain(DictDomain.from_mapping({"b": ItemDomain()}))


@pytest.mark.parametrize("d", [seq(length=3), SetDomain(), TreeDomain(), ItemDomain()])
def test_sub_self(d):
    assert d.is_sub(d)


# Refine ====


class Rate(Refine):
    rate: int


def test_refine_sub():
    assert seq(ItemDomain(), -1, P, Rate(rate=16)).is_sub(seq())
    assert not seq().is_sub(seq(ItemDomain(), -1, P, Rate(rate=16)))


def test_int_range():
    d = ItemDomain(
        refine=Refines.of(DTypeRefine(family="int"), RangeRefine(low=0, high=9))
    )
    assert torch.tensor([0, 9]) in d
    assert torch.tensor([10]) not in d
    assert d.is_sub(ItemDomain())
    assert d.is_sub(INT)
    assert not INT.is_sub(d)


def test_refine_value():
    assert not seq(ItemDomain(), -1, P, Rate(rate=16)).is_sub(
        seq(ItemDomain(), -1, P, Rate(rate=8))
    )
