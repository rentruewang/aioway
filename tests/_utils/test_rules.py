# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway._utils import (
    DictRuleList,
    eq_rule_list,
    is_rule_list,
    seq_rule_list,
    type_rule_list,
)


def _num(x):
    return "num"


def _str(x):
    return "str"


def _types():
    rules = type_rule_list()
    rules.register(bool)(_num)
    rules.register(int, float)(_num)
    rules.register(str)(_str)
    return rules


class TestSeq:
    def test_call(self):
        rules = seq_rule_list((lambda x: x == 1, _num))
        rules.register(lambda x: isinstance(x, str))(_str)
        assert rules(1) == "num"
        assert rules("a") == "str"
        assert rules(2) is None

    def test_order(self):
        rules = seq_rule_list((lambda _: True, _num), (lambda _: True, _str))
        assert rules(0) == "num"

    def test_rules(self):
        cond = lambda x: x == 1
        rules = seq_rule_list((cond, _num))
        assert [(i.cond, i.handler) for i in rules.rules()] == [(cond, _num)]

    def test_copy(self):
        rules = seq_rule_list((lambda x: x == 1, _num))
        new = rules.copy()
        new.register(lambda x: x == 2)(_num)
        assert len(rules) == 1 and len(new) == 2

    def test_repr(self):
        rules = seq_rule_list((callable, _num))
        assert repr(rules) == "SeqRuleList: {\n    callable => _num\n}"


class TestType:
    def test_get(self):
        rules = _types()
        assert rules[int] is _num
        assert rules[str] is _str
        with pytest.raises(KeyError):
            rules[type(None)]

    def test_mro(self):
        class Sub(str): ...

        rules = _types()
        assert Sub in rules
        assert rules[Sub] is _str

    def test_mapping(self):
        rules = _types()
        assert list(rules.keys()) == [bool, int, float, str]
        assert rules[bool] is _num
        assert bytes not in rules
        rules[bytes] = _str
        assert rules[bytes] is _str

    def test_rules(self):
        assert [(i.cond, i.handler) for i in _types().rules()] == [
            (bool, _num),
            (int, _num),
            (float, _num),
            (str, _str),
        ]

    def test_repr(self):
        assert repr(_types()) == (
            "TypeRuleList: {\n" "    bool, float, int => _num\n" "    str => _str\n" "}"
        )


class TestEq:
    def test_get(self):
        rules: DictRuleList[typing.Any, str] = eq_rule_list((1, _num), (2, _num))
        assert rules[1] is _num
        assert 3 not in rules

    def test_repr(self):
        rules = eq_rule_list((1, _num), (2, _num))
        assert repr(rules) == "EqRuleList: {\n    == 1, == 2 => _num\n}"


class TestIs:
    def test_get(self):
        a, b = [], []
        rules = is_rule_list((a, _num))
        assert rules[a] is _num
        assert b not in rules

    def test_mapping(self):
        a = []
        rules = is_rule_list()
        rules.register(a)(_num)
        assert list(rules.keys()) == [a]
        assert rules[a] is _num
        del rules[a]
        assert len(rules) == 0
