# Copyright (c) AIoWay Authors - All Rights Reserved

import enum
import typing
from collections import abc as cabc

import pytest

from aioway.ops import ABCEnumMeta, Refine, SearchExtends, TypeReq


class Color(SearchExtends, enum.Enum, metaclass=ABCEnumMeta):
    ANY = "any"
    RED = "red"
    DARK_RED = "dark_red"

    def _extends_bases(self) -> cabc.Sequence[Color]:
        match self:
            case self.ANY:
                return []
            case self.RED:
                return [self.ANY]
            case self.DARK_RED:
                return [self.RED]


class Rate(Refine):
    rate: int


class A:
    pass


class B(A):
    pass


def test_search():
    assert Color.DARK_RED.is_sub(Color.ANY)
    assert not Color.ANY.is_sub(Color.RED)


def test_self():
    assert Color.RED.is_sub(Color.RED)
    assert TypeReq(A).is_sub(TypeReq(A))


def test_direct():
    assert TypeReq(B).is_sub(TypeReq(A))
    assert not TypeReq(A).is_sub(TypeReq(B))


def test_direct_other():
    assert not TypeReq(B).is_sub(Color.ANY)


def test_refine_eq():
    assert Rate(rate=16).is_sub(Rate(rate=16))
    assert not Rate(rate=16).is_sub(Rate(rate=8))


def test_refine_simple():
    with pytest.raises(TypeError):
        rate: typing.Any = [16]
        Rate(rate=rate)
