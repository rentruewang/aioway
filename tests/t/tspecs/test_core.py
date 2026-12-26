# Copyright (c) AIoWay Authors - All Rights Reserved

import tensordict as td
import torch

from aioway.t import (
    AxisOrdering,
    DTypeTSpec,
    LowerTSpec,
    SeqTSpec,
    SetTSpec,
    TDictTSpec,
    TensorTSpec,
    TNode,
    TreeTSpec,
    TSet,
    UpperTSpec,
)

T, S, P = AxisOrdering.TEMPORAL, AxisOrdering.SPATIAL, AxisOrdering.PLAIN


def seq(inner=TensorTSpec(), length=-1, ordering=P):
    return SeqTSpec(inner, length, ordering=ordering)


def sset(inner=TensorTSpec(), length=-1):
    return SetTSpec(inner, length)


INT = TensorTSpec() & DTypeTSpec("int")
FLOAT = TensorTSpec() & DTypeTSpec("float")


def grid(*shape):
    d = TensorTSpec()
    for n in reversed(shape):
        d = seq(d, n, S)
    return d


class Leaf(TNode):
    def children(self):
        return []


class TestItem:
    def test_any_shape(self):
        assert torch.zeros(2, 3) in TensorTSpec()

    def test_dtype(self):
        assert torch.zeros(2) in FLOAT
        assert torch.zeros(2) not in INT

    def test_lower(self):
        d = INT & LowerTSpec(0)
        assert torch.tensor([0, 9]) in d
        assert torch.tensor([-1]) not in d

    def test_upper(self):
        d = INT & UpperTSpec(9)
        assert torch.tensor([0, 9]) in d
        assert torch.tensor([10]) not in d


class TestDict:
    def test_fields(self):
        d = TDictTSpec.from_mapping({"a": TensorTSpec()})
        assert td.TensorDict(a=torch.zeros(2), b=torch.zeros(2)) in d
        assert td.TensorDict(b=torch.zeros(2)) not in d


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
        row = TDictTSpec.from_mapping({"a": TensorTSpec()})
        assert td.TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]) in seq(
            row, length=3
        )
        assert td.TensorDict(a=torch.zeros(2, 4), batch_size=[2, 4]) not in seq(
            row, length=3
        )


class TestSet:
    def test_tset(self):
        s = TSet([torch.zeros(2), torch.ones(2)])
        assert s in sset(TensorTSpec(), 2)
        assert s not in sset(TensorTSpec(), 3)

    def test_padded(self):
        assert torch.zeros(4, 2) in sset(length=2)


class TestTree:
    def test_data(self):
        node = Leaf(
            data=td.TensorDict(a=torch.zeros(4), batch_size=[4]), batch_size=[4]
        )
        assert node in TreeTSpec(TDictTSpec.from_mapping({"a": TensorTSpec()}))
        assert node not in TreeTSpec(TDictTSpec.from_mapping({"b": TensorTSpec()}))
