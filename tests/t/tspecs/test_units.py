# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import torch

from aioway.t import AnyTSpec, NotNullTSpec, UnitTSpec


def test_unit_accepts_only_none():
    assert None in UnitTSpec()
    assert typing.cast(typing.Any, torch.rand(2)) not in UnitTSpec()


def test_not_null_rejects_none():
    assert None not in NotNullTSpec()
    assert torch.rand(2) in NotNullTSpec()


def test_any_accepts_both():
    assert None in AnyTSpec()
    assert torch.rand(2) in AnyTSpec()
