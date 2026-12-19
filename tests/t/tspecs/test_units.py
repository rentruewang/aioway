# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import torch

from aioway.t import AnyTSpec, NotNullTSpec, UnitTSpec, tensor_tspec


def test_unit_accepts_only_none():
    assert None in UnitTSpec()
    assert typing.cast(typing.Any, torch.rand(2)) not in UnitTSpec()


def test_not_null_rejects_none():
    assert None not in NotNullTSpec()
    assert torch.rand(2) in NotNullTSpec()


def test_any_accepts_both():
    assert None in AnyTSpec()
    assert torch.rand(2) in AnyTSpec()


def test_order():
    assert tensor_tspec().is_sub(NotNullTSpec())
    assert NotNullTSpec().is_sub(AnyTSpec())
    assert UnitTSpec().is_sub(AnyTSpec())


def test_unit_and_not_null_are_disjoint():
    assert not UnitTSpec().is_sub(NotNullTSpec())
    assert not NotNullTSpec().is_sub(UnitTSpec())
