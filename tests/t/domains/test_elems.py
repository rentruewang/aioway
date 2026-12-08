# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest
import tensordict as td
import torch

from aioway.t import (
    FloatTensorDomain,
    IntTensorDomain,
    InvalidValueForDomain,
    Pair,
    PairDomain,
    TDictDomain,
    TensorDomain,
)

# Pairs ====


def test_pair_domain():
    PairDomain().check(
        Pair(input=torch.rand(2, 3), target=torch.rand(2), batch_size=[2])
    )

    with pytest.raises(InvalidValueForDomain):
        tensor: typing.Any = torch.randn(2, 3)
        PairDomain().check(tensor)


def test_pair_domain_fields():
    pair = Pair(input=torch.rand(2, 3), target=torch.arange(2), batch_size=[2])
    PairDomain(FloatTensorDomain(), IntTensorDomain()).check(pair)

    with pytest.raises(InvalidValueForDomain):
        PairDomain(IntTensorDomain(), IntTensorDomain()).check(pair)

    assert PairDomain(FloatTensorDomain(), IntTensorDomain()).is_sub(PairDomain())
    assert not PairDomain().is_sub(PairDomain(FloatTensorDomain(), IntTensorDomain()))


# Dicts ====


class TestDictDomain:
    def test_check(self):
        tdict = td.TensorDict(x=torch.rand(2, 3), y=torch.arange(2), batch_size=[2])
        TDictDomain.from_mapping({"x": FloatTensorDomain()}).check(tdict)

        with pytest.raises(InvalidValueForDomain):
            TDictDomain.from_mapping({"x": IntTensorDomain()}).check(tdict)

        with pytest.raises(InvalidValueForDomain):
            TDictDomain.from_mapping({"z": TensorDomain()}).check(tdict)

    def test_hierarchy(self):
        floats = TDictDomain.from_mapping({"x": FloatTensorDomain()})
        tensors = TDictDomain.from_mapping({"x": TensorDomain()})

        assert floats.is_sub(tensors)
        assert not tensors.is_sub(floats)
        assert not floats.is_sub(TDictDomain.from_mapping({"y": TensorDomain()}))
