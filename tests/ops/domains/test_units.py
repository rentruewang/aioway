# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import torch

from aioway.ops import AnyDomain, NotNullDomain, UnitDomain, tensor_domain


def test_unit_accepts_only_none():
    assert None in UnitDomain()
    assert typing.cast(typing.Any, torch.rand(2)) not in UnitDomain()


def test_not_null_rejects_none():
    assert None not in NotNullDomain()
    assert torch.rand(2) in NotNullDomain()


def test_any_accepts_both():
    assert None in AnyDomain()
    assert torch.rand(2) in AnyDomain()


def test_order():
    assert tensor_domain().is_sub(NotNullDomain())
    assert NotNullDomain().is_sub(AnyDomain())
    assert UnitDomain().is_sub(AnyDomain())


def test_unit_and_not_null_are_disjoint():
    assert not UnitDomain().is_sub(NotNullDomain())
    assert not NotNullDomain().is_sub(UnitDomain())
