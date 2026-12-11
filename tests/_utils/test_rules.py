# Copyright (c) AIoWay Authors - All Rights Reserved

import typing

import pytest

from aioway._utils import (
    EqRule,
    EqRuleList,
    IsRule,
    TypeRule,
    eq_rule_list,
    is_rule_list,
    reg_rule_list,
    rule_list,
    type_rule_list,
)


def _num(x):
    return "num"


def _str(x):
    return "str"


def _rules():
    rules = type_rule_list()
    rules.register_type(bool)(_num)
    rules.register_type((int, float))(_num)
    rules.register_type(str)(_str)
    return rules


class TestTypeRuleList:
    def test_call(self):
        rules = _rules()
        assert rules(1) == "num"
        assert rules("a") == "str"
        assert rules(None) is None

    def test_mapping(self):
        rules = _rules()
        assert list(rules.keys()) == [bool, int, float, str]
        assert rules[bool] is _num
        assert rules[str] is _str
        assert dict(rules.items()) == {bool: _num, int: _num, float: _num, str: _str}

    def test_missing(self):
        rules = _rules()
        assert bytes not in rules
        with pytest.raises(KeyError):
            rules[bytes]

    def test_mro(self):
        class Sub(str): ...

        rules = _rules()
        assert rules(Sub()) == "str"
        with pytest.raises(KeyError):
            rules[Sub]

    def test_setitem(self):
        rules = _rules()
        rules[bytes] = _str
        assert rules(b"") == "str"
        rules[bool] = _str
        assert rules(True) == "str"
        assert rules(1) == "num"

    def test_repr(self):
        assert repr(_rules()) == (
            "TypeRuleList: {\n" "    bool, float, int => _num\n" "    str => _str\n" "}"
        )


class TestEqRuleList:
    def test_call(self):
        rules: EqRuleList[typing.Any, str] = eq_rule_list(EqRule(1, _num))
        rules.register_eq("a")(_str)
        assert rules(1) == "num"
        assert rules("a") == "str"
        assert rules(2) is None
        assert rules([]) is None

    def test_mapping(self):
        rules = eq_rule_list()
        rules.register_eq(1)(_num)
        assert dict(rules.items()) == {1: _num}

    def test_repr(self):
        rules = eq_rule_list(EqRule(1, _num), EqRule(2, _num))
        assert repr(rules) == "EqRuleList: {\n    == 1, == 2 => _num\n}"


class TestIsRuleList:
    def test_call(self):
        a, b = [], []
        rules = is_rule_list(IsRule(a, _num))
        assert rules(a) == "num"
        assert rules(b) is None

    def test_mapping(self):
        a = []
        rules = is_rule_list()
        rules.register_is(a)(_num)
        assert list(rules.keys()) == [a]
        assert rules[a] is _num
        del rules[a]
        assert len(rules) == 0


class TestFactories:
    def test_empty(self):
        assert len(rule_list()) == len(reg_rule_list()) == 0
        assert len(type_rule_list()) == len(eq_rule_list()) == len(is_rule_list()) == 0

    def test_init(self):
        assert type_rule_list(TypeRule(int, _num))(1) == "num"
        rules = reg_rule_list()
        rules.register_eq(1)(_num)
        assert rules(1) == "num"
