# Copyright (c) AIoWay Authors - All Rights Reserved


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

    def test_rules_of(self):
        rules = _rules()
        assert [r.types for r in rules.rules_of(bool)] == [bool, (int, float)]
        assert rules.rules_of(bytes) == []

    def test_groups(self):
        assert _rules().groups() == {_num: (bool, int, float), _str: (str,)}


class TestFactories:
    def test_empty(self):
        assert len(rule_list()) == len(reg_rule_list()) == 0
        assert len(type_rule_list()) == 0

    def test_init(self):
        assert type_rule_list(TypeRule(int, _num))(1) == "num"
        rules = reg_rule_list()
        rules.register_eq(1)(_num)
        assert rules(1) == "num"
