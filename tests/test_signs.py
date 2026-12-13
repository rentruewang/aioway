# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing
from collections import abc as cabc

import pytest
import torch
from torch import nn

from aioway._pytrees import (
    keystr,
    tree_flatten,
    tree_flatten_with_path,
    tree_map,
    tree_structure,
    tree_unflatten,
)
from aioway._signs import (
    CallBoundArgs,
    CallParam,
    CallSign,
    ParamKind,
    call_param,
    call_sign,
    call_sign_from_callable,
    call_sign_from_names,
)
from aioway._signs.domains import DomainBoundArgs, domain_param, domain_sign
from aioway.ops import nn_forward_sign
from aioway.ops.domains import AnyDomain, tensor_domain


def _add_i(a: int, b: int) -> int:
    return a + b


def _add_f(a: float, b: float) -> float:
    return a + b


def _add(a, b):
    return a + b


def _greet(
    name: str, /, greeting: str = "hi", *args, loud: bool = False, **kwargs
) -> str:
    return f"{greeting} {name}"


class AddModule(nn.Module):
    def forward(self, x: int, y: int = 0) -> int:
        return x + y


@pytest.fixture(scope="class")
def add():
    return call_sign_from_callable(_add)


@pytest.fixture(scope="class")
def greet():
    return call_sign_from_callable(_greet)


@pytest.fixture(scope="class")
def add_i():
    return call_sign_from_callable(_add_i)


@pytest.fixture(scope="class")
def add_f():
    return call_sign_from_callable(_add_f)


class TestSign:

    @pytest.fixture(params=[torch.sum, torch.add, torch.max])
    def torch_func(self, request: pytest.FixtureRequest):
        return request.param

    def test_torch_functions(self, torch_func: cabc.Callable):
        sign = call_sign_from_callable(torch_func)
        assert isinstance(sign, CallSign)
        assert isinstance(sign.to_inspect(), inspect.Signature)

    def test_hashable(self, add_i, add_f, add):
        # If it can be put into `set`, it is hashable.
        signs = {add_i, add_f, add}

        assert len(signs) == 3

    def test_not_equal(self, add_i: CallSign, add_f: CallSign, add: CallSign):
        assert add_i != add_f
        assert add_i != add
        assert add_f != add

    def test_outline_equal(self, add_i: CallSign, add_f: CallSign, add: CallSign):
        assert add_i.strip_type() == add_f.strip_type() == add.strip_type()

    def test_eq_inspect_signature(self, greet: CallSign):
        assert greet == inspect.signature(_greet)

    def test_eq_kwonly_order(self):
        a = CallSign.from_inspect(inspect.signature(lambda *, x, y: 0))
        b = CallSign.from_inspect(inspect.signature(lambda *, y, x: 0))

        assert a == b
        assert hash(a) == hash(b)

    def test_params(self, greet: CallSign):
        assert list(greet.params) == ["name", "greeting", "args", "loud", "kwargs"]
        assert greet.param_list == tuple(greet.params.values())
        assert greet.argc == 5

    def test_return_annotation(self, greet: CallSign, add: CallSign):
        assert greet.return_annotation is str
        assert not greet.returns_any_type
        assert add.returns_any_type

    def test_strip_type_keeps_defaults(self, greet: CallSign):
        stripped = greet.strip_type()

        assert all(param.is_any_type for param in stripped.param_list)
        assert stripped.returns_any_type
        assert stripped.params["greeting"].default == "hi"

    def test_from_inputs(self, add: CallSign):
        assert call_sign_from_names(["a", "b"]) == add

    def test_apply_defaults(self, greet: CallSign):
        assert greet.apply("bob") == {
            "name": "bob",
            "greeting": "hi",
            "args": (),
            "loud": False,
            "kwargs": {},
        }

    def test_bad_args(self, add: CallSign):
        with pytest.raises(TypeError):
            add.bind(1, 2, 3)

    def test_drop_first(self, add: CallSign):
        assert list(add.drop_first().params) == ["b"]

    def test_args_annot(self, add_i: CallSign, add_f: CallSign, add: CallSign):
        # Missing annotations match anything.
        assert add_i.args_annot() == add.args_annot()
        assert add_i.args_annot() != add_f.args_annot()

    def test_name_match(self, add: CallSign):
        assert add.args_annot() != call_sign_from_names(["a", "c"]).args_annot()

    @pytest.mark.parametrize(
        "module", [AddModule, AddModule()], ids=["type", "instance"]
    )
    def test_from_nn_forward(self, module):
        sign = nn_forward_sign(module)

        assert list(sign.params) == ["x", "y"]
        assert sign.return_annotation is int

    @typing.no_type_check
    def test_nn_forward_only_nn(self):
        with pytest.raises(TypeError):
            nn_forward_sign(int)

    def test_predicates(self, greet: CallSign):
        name, greeting, args, loud, kwargs = greet.param_list

        assert name.is_positional_only
        assert greeting.is_positional_or_keyword
        assert args.is_var_positional
        assert loud.is_keyword_only
        assert kwargs.is_var_keyword


class TestBoundArgs:

    @pytest.fixture(scope="class")
    @classmethod
    def bound(cls, greet: CallSign):
        return greet.bind("bob", "hey", 1, 2, loud=True, extra=3)

    def test_bind(self, bound: CallBoundArgs):
        assert isinstance(bound, CallBoundArgs)
        assert isinstance(bound.to_inspect(), inspect.BoundArguments)
        assert bound.arguments == {
            "name": "bob",
            "greeting": "hey",
            "args": (1, 2),
            "loud": True,
            "kwargs": {"extra": 3},
        }

    def test_apply_defaults(self, greet: CallSign):
        bound = greet.bind("bob")
        bound = bound.apply_defaults()
        assert bound.arguments == {
            "name": "bob",
            "greeting": "hi",
            "args": (),
            "loud": False,
            "kwargs": {},
        }
        assert greet.apply("bob") == bound.arguments

    def test_args_kwargs(self, bound: CallBoundArgs):
        assert bound.args == ("bob", "hey", 1, 2)
        assert bound.kwargs == {"loud": True, "extra": 3}
        assert _greet(*bound.args, **bound.kwargs) == "hey bob"

    def test_sign(self, greet: CallSign, bound: CallBoundArgs):
        assert isinstance(bound.sign, CallSign)
        assert bound.sign == greet
        assert bound.sign.to_inspect() == greet.to_inspect()

        # Binding the same call through `.sign` gives back the same `CallBoundArgs`.
        assert bound.sign.bind(*bound.args, **bound.kwargs) == bound

    def test_mapping_like(self, bound: CallBoundArgs):
        assert len(bound) == 5
        assert list(bound.keys()) == ["name", "greeting", "args", "loud", "kwargs"]
        assert bound["name"] == "bob"
        assert {name: bound[name] for name in bound.keys()} == bound.arguments

    def test_eq(self, greet: CallSign, bound: CallBoundArgs):
        assert bound == greet.bind("bob", "hey", 1, 2, loud=True, extra=3)
        assert bound == bound.to_inspect()
        assert bound.to_inspect() == bound
        assert bound == dict(bound.arguments)
        assert bound != greet.bind("bob")
        assert bound != "whatev"

    def test_repr_str(self, bound: CallBoundArgs):
        assert repr(bound) == repr(bound.to_inspect())
        assert str(bound) == str(bound.to_inspect())

    def test_tensors(self, add: CallSign):
        a, b = torch.ones(2), torch.zeros(2)
        bound = add.bind(a, b)

        assert [id(t) for t in bound.tensors] == [id(a), id(b)]
        assert bound.tensors == bound.tensors

    def test_tree_flatten(self, greet: CallSign, bound: CallBoundArgs):
        leaves, spec = tree_flatten(bound)

        # The `*args` tuple and the `**kwargs` dict are flattened as well.
        assert leaves == ["bob", "hey", 1, 2, True, 3]

        rebuilt = tree_unflatten(leaves, spec)
        assert isinstance(rebuilt, CallBoundArgs)
        assert rebuilt == bound
        assert rebuilt.sign == greet

    def test_tree_flatten_with_path(self, bound: CallBoundArgs):
        flat, _ = tree_flatten_with_path(bound)

        assert [keystr(path) for path, _ in flat] == [
            "['name']",
            "['greeting']",
            "['args'][0]",
            "['args'][1]",
            "['loud']",
            "['kwargs']['extra']",
        ]

    def test_tree_map(self, add: CallSign):
        bound = add.bind(torch.ones(2), b=torch.ones(2))
        doubled = tree_map(lambda t: t * 2, bound)

        assert isinstance(doubled, CallBoundArgs)
        assert doubled.sign == add
        assert torch.equal(_add(*doubled.args, **doubled.kwargs), torch.full([2], 4.0))

    def test_tree_map_many(self, greet: CallSign):
        # Once defaults are applied, the same parameters are always bound,
        # and calls that differ only in values share one tree structure.
        first = greet.bind("bob", loud=True).apply_defaults()
        second = greet.bind("eve", "yo").apply_defaults()

        assert tree_structure(first) == tree_structure(second)

        picked = tree_map(lambda x, y: (x, y), first, second)
        assert picked.arguments["name"] == ("bob", "eve")
        assert picked.arguments["loud"] == (True, False)

    def test_bind_no_default(self, greet: CallSign):
        bound = greet.bind("bob")
        assert bound.arguments == {"name": "bob"}

        applied = bound.apply_defaults()
        assert applied is not bound
        assert applied.arguments == greet.apply("bob")

    def test_ne_dict(self, bound: CallBoundArgs):
        assert bound != {"name": "bob", "greeting": "bye"}

    def test_tensors_nested(self, greet: CallSign):
        a, b = torch.ones(1), torch.ones(2)
        bound = greet.bind("bob", "hey", a, extra=b)

        assert [id(t) for t in bound.tensors] == [id(a), id(b)]

    def test_tensors_apply_defaults(self):
        x, w = torch.ones(2), torch.ones(2)
        bound = call_sign_from_callable(lambda x, w=w: x * w).bind(x)
        assert len(bound.tensors) == 1

        bound = bound.apply_defaults()
        assert len(bound.tensors) == 2

    def test_from_no_bind(self, greet: CallSign):
        # `.bind` can't pass the positional-only `name` by name.
        with pytest.raises(TypeError):
            greet.bind(name="bob", greeting="yo")

        bound = CallBoundArgs(greet, frozendict({"greeting": "yo", "name": "bob"}))

        assert list(bound.keys()) == ["name", "greeting"]  # signature order
        assert _greet(*bound.args, **bound.kwargs) == "yo bob"

        with pytest.raises(TypeError):
            CallBoundArgs(greet, frozendict({"nope": 1}))

    def test_from_iters(self):
        a, b = torch.ones(1), torch.zeros(1)
        bound = CallBoundArgs.from_iters(iter([a, b]))

        assert list(bound.keys()) == ["t0", "t1"]
        assert bound["t0"] is a and bound["t1"] is b

        prefix_x = lambda i: f"x{i}"
        assert list(CallBoundArgs.from_iters([a], key_func=prefix_x).keys()) == ["x0"]

    def test_from_dict(self):
        x, y = torch.ones(1), torch.zeros(1)
        bound = CallBoundArgs.from_dict({"y": y, "x": x})

        # Parameters follow the mapping's order, not alphabetical.
        assert bound.sign == call_sign_from_names(["y", "x"])
        assert bound["y"] is y and bound["x"] is x
        assert [id(t) for t in bound.tensors] == [id(y), id(x)]


class TestParamKind:

    @pytest.mark.parametrize("kind", list(ParamKind))
    def test_round_trip(self, kind: ParamKind):
        assert ParamKind.from_inspect(kind.to_inspect()) == kind

    @pytest.mark.parametrize("kind", list(ParamKind))
    def test_eq_inspect(self, kind: ParamKind):
        assert kind == kind.to_inspect()
        assert kind.to_inspect() == kind
        assert not kind != kind.to_inspect()

    def test_ne_other_kind(self):
        assert ParamKind.KEYWORD_ONLY != ParamKind.VAR_KEYWORD
        assert ParamKind.KEYWORD_ONLY != inspect.Parameter.VAR_KEYWORD

    def test_eq_str(self):
        assert ParamKind.KEYWORD_ONLY == "keyword_only"
        assert ParamKind.KEYWORD_ONLY == "KEYWORD_ONLY"
        assert ParamKind.KEYWORD_ONLY != "var_keyword"

    def test_hashable(self):
        assert len(set(ParamKind)) == 5


class TestParam:

    def test_build_defaults(self):
        param = call_param("x")

        assert param == inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD)
        assert param.kind is ParamKind.POSITIONAL_OR_KEYWORD
        assert param.default_is_empty
        assert param.is_any_type

    def test_build_all_fields(self):
        param = call_param(
            "flag", ParamKind.KEYWORD_ONLY, default=False, annotation=bool
        )

        assert param.name == "flag"
        assert param.is_keyword_only
        assert param.default is False
        assert param.annotation is bool
        assert not param.is_any_type

    def test_build_invalid_name(self):
        with pytest.raises(ValueError):
            call_param("not valid")

    def test_eq(self):
        parameter = inspect.Parameter("x", inspect.Parameter.KEYWORD_ONLY)

        assert CallParam.from_inspect(parameter) == CallParam.from_inspect(parameter)
        assert CallParam.from_inspect(parameter) == parameter
        assert parameter == CallParam.from_inspect(parameter)
        assert CallParam.from_inspect(parameter) != "x"

    def test_hashable(self):
        assert len({call_param("x"), call_param("x"), call_param("y")}) == 2

    def test_strip_type(self):
        param = call_param("x", default=1, annotation=int)

        assert param.strip_type() == call_param("x", default=1)


def test_kinds():
    # `Any`: the wrong kinds are caught by the type check, here by the run time check.
    dom: typing.Any = AnyDomain()
    typ: typing.Any = int

    assert call_param("x", annotation=typ).annotation is int
    assert domain_param("x", annotation=dom).annotation is dom

    with pytest.raises(TypeError):
        call_param("x", annotation=dom)

    with pytest.raises(TypeError):
        domain_param("x", annotation=typ)

    assert call_sign([call_param("x")]) != domain_sign([domain_param("x")])
    assert isinstance(domain_sign().bind(), DomainBoundArgs)


def test_domain_inspect():
    any_, tensor = AnyDomain(), tensor_domain()

    param = domain_param("x", annotation=any_)
    assert param.to_inspect().annotation is inspect.Parameter.empty
    assert param != domain_param("x", annotation=tensor)

    sign = domain_sign([param], return_annotation=any_)
    assert sign.to_inspect().return_annotation is inspect.Signature.empty
    assert sign != domain_sign([param], return_annotation=tensor)
    assert sign != domain_sign([domain_param("x", annotation=tensor)])
