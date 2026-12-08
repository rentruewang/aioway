# Copyright (c) AIoWay Authors - All Rights Reserved


import pytest

from aioway._utils import TypeRule, reg_rule_list, rule_list, type_rule_list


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
        assert rules(None) is NotImplemented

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

    def test_groups(self):
        groups = [(set(ts), impl) for ts, impl in _rules().groups()]
        assert groups == [({bool, int, float}, _num), ({str}, _str)]

    def test_repr(self):
        assert (
            repr(_rules())
            == "TypeRuleList[bool => _num, int => _num, float => _num, str => _str]"
        )


class TestFactories:
    def test_empty(self):
        assert len(rule_list()) == len(reg_rule_list()) == 0
        assert len(type_rule_list()) == 0

    def test_init(self):
        assert type_rule_list(TypeRule(int, _num))(1) == "num"
        rules = reg_rule_list()
        rules.register_eq(1)(_num)
        assert rules(1) == "num"
