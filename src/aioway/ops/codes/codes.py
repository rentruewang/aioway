# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import functools
import itertools
import textwrap
import typing
from collections import abc as cabc

import jinja2 as j2
import loguru as L
import torch
from rich import syntax
from torch import nn

from aioway._pytrees import keystr, tree_flatten_with_path
from aioway._signs import TSpecSign
from aioway._utils import AnyDict, any_dict, render_fcall_str
from aioway.ops.funcs import Func, func_input_op, is_func_input_thunk
from aioway.ops.thunks import Thunk

from .lhs import LHS_RULES, LhsItem
from .rhs import RHS_RULES, RhsItem

__all__ = ["CodeRender", "render_op_func", "render_op_module", "VarName"]


class CodeRender(typing.Protocol):
    "Rendered code, printable as text or with `rich`."

    def __str__(self) -> str:
        "The source code."

    def __rich__(self) -> typing.Any:
        "The source code, highlighted for `rich`."


def render_op_func(func: Func, name: str = "forward") -> CodeRender:
    "Render the `Func` as a python function."
    # No `modules`, there is no `self` in a plain function.
    return _FuncRenderer(func=func, vars=VarName(), members=None, name=name)()


def render_op_module(func: Func, name: str = "Module") -> CodeRender:
    "Render the `Func` as an `nn.Module` class."
    return _render_module(func, name, itertools.count(1))


# The renderer itself ====


class VarName:
    """
    The convenient variable name manager.
    """

    def __init__(
        self,
        vars: AnyDict[typing.Any, str] | None = None,
        count: cabc.Iterator | None = None,
    ) -> None:
        "Start from `vars` and `count` if given, or else empty."
        self.vars: AnyDict[typing.Any, str] = vars or any_dict()
        self._count: cabc.Iterator[int] = itertools.count(1) if count is None else count

    def __contains__(self, obj) -> bool:
        "Whether `obj` is named."
        return obj in self.vars

    def __repr__(self) -> str:
        "The names, as a dict."
        return repr(self.vars)

    def __len__(self) -> int:
        "The number of named objects."
        return len(self.vars)

    def __getitem__(self, var: typing.Any) -> str:
        "The name of `var`."
        return self.vars[var]

    def __setitem__(self, var: typing.Any, name: str) -> None:
        "Name `var`, and the tensors inside it."
        if not isinstance(name, str):
            raise TypeError(f"Expected a string, but {name=} is  not a string.")

        self.vars[var] = name
        self.index_sub_attr(var)

    def index_sub_attr(self, tree: typing.Any) -> None:
        "Name the tensors inside `var` by their path from it, e.g. `tdict['a']`."

        if tree not in self:
            raise KeyError(f"{tree=} is not named yet.")

        for path, leaf in tree_flatten_with_path(tree)[0]:
            # A tensor that already has a name keeps it.
            if isinstance(leaf, torch.Tensor) and leaf not in self:
                self.vars[leaf] = self[tree] + keystr(path)

    def get_or_name(self, var: typing.Any) -> str:
        """
        Get the name if found. Or else create a new name (with the `new` function).
        """

        if var not in self:
            # Using `__setitem__` s.t. sub tensors are also named.
            self[var] = self.new(var)

        return self[var]

    def new(self, var) -> str:
        """
        Create a new name for the variable.

        `tensor_<n>` for tensors, the `Op`'s lowercase type name for `Thunk`s,
        the lowercase type name for others.
        """
        if isinstance(var, torch.Tensor):
            typ = torch.Tensor
        elif isinstance(var, Thunk):
            typ = type(var.op)
        else:
            typ = type(var)

        prefix = typ.__name__.lower()
        next_int = next(self._count)
        return f"{prefix}_{next_int}"


# The function renderer ====


class _FuncRenderer:
    """
    Render the `Func` as a python function.

    Tensors inside other objects (inputs or results) are named by their path,
    e.g. `tdict['a']`.
    """

    TYPE = str
    "The type of the rendered code."

    def __init__(
        self,
        func: Func,
        vars: VarName,
        members: VarName | None,
        name: str = "forward",
    ) -> None:
        "Render `func`, each statement is `LHS_RULES` + `RHS_RULES`."
        self._func = func
        self._vars = vars
        self._members = members
        self._name = name

    @typing.final
    def __call__(self):
        "Render the function."
        # Name each input after its parameter in the signature.
        for op in self.inputs:
            self.vars[op] = func_input_op(op).name

        L.logger.debug("Prepare walking the {} instructions.", len(self.instrs))

        # Render the steps one by one in topo sorted order, the last is the `return`.
        body_lines = [self._stmt(op) for op in self.instrs]

        return _FuncRender(
            name=self._name, params=self.func.__tspec_sign__, lines=body_lines
        )

    def _stmt(self, op: Thunk) -> str:
        """
        The statement, `lhs` + `rhs`.

        The rules themselves are extensible, and generic,
        and states (already named vars) are passed in s.t. it knows how to render.
        """

        # RHS first, s.t. an op that can't be rendered fails before being named.
        if (rhs := RHS_RULES(RhsItem(op, self.vars, self._members))) is None:
            raise TypeError(f"Cannot render {type(op)=}.")

        if (lhs := LHS_RULES(LhsItem(op, self.vars, self.outputs))) is None:
            raise TypeError(f"No LHS for {type(op)=}.")

        return lhs + rhs

    @property
    def vars(self) -> VarName:
        "The variable manager."
        return self._vars

    @property
    def func(self) -> Func:
        "The function to render."
        return self._func

    @property
    def ops(self) -> list[Thunk]:
        "All ops, linearly ordered (post order)."
        return list(self.func.lines)

    @property
    def instrs(self) -> list[Thunk]:
        "The ops rendered as statements, all but the inputs. Includes outputs."
        return [
            op for op in self.ops if not is_func_input_thunk(op) or op is self.outputs
        ]

    @property
    def inputs(self) -> list[Thunk]:
        "The function's inputs."
        return [op for op in self.ops if is_func_input_thunk(op)]

    @property
    def outputs(self):
        "The function's output."
        return self.func.output


# Convenient object that can be used in different contexts ====


@dcls.dataclass(frozen=True, slots=False)
class _FuncRender:
    "A rendered python function."

    name: str
    "The function name."

    params: TSpecSign
    "The function signature."

    lines: list[str]
    "The body statements, the last is the `return`."

    def __str__(self) -> str:
        "The function's source code."
        return _function_renderer()(
            name=self.name,
            param_list=str(self.params),
            body=self.lines,
        )

    def __rich__(self):
        "The source code, highlighted for `rich`."
        return syntax.Syntax(str(self), lexer="py")


@dcls.dataclass(frozen=True, slots=False)
class _ModuleRenderer:
    "A rendered `nn.Module` class."

    name: str
    "The class name."

    members: dict[str, str]
    "The `self.<name>`s set in `__init__`, and their source code."

    params: list[str]
    "The parameters of `__init__`: members that are not modules, e.g. optimizers."

    inner: list[_ModuleRenderer]
    "The classes of the `Func`s called, they come first."

    forward: _FuncRender
    "The `forward` method, without `self`."

    def __str__(self) -> str:
        "The class's source code, with `self` added to `forward`."
        forward = _function_renderer()(
            name=self.forward.name,
            param_list=_with_self(str(self.forward.params)),
            body=self.forward.lines,
        )
        code = _module_renderer()(
            name=self.name, params=self.params, members=self.members, forward=forward
        )
        return "".join(map(str, [*self.inner, code]))

    def __rich__(self):
        "The source code, highlighted for `rich`."
        return syntax.Syntax(str(self), lexer="py")


def _render_module(func: Func, name: str, count: cabc.Iterator[int]) -> _ModuleRenderer:
    """
    Render `func` as a class. `count` is shared with the inner ones, s.t. names don't clash.

    E.g. `relu(linear(x))`::

        class Module(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_1 = Linear(in_features=4, out_features=8, bias=True)

            def forward(self, x):
                moduleop_1 = self.linear_1(x)
                return torch.relu(moduleop_1)
    """

    names = VarName(count=count)
    forward = _FuncRenderer(func=func, vars=VarName(), members=names)()

    members: dict[str, str] = {}
    params: list[str] = []
    inner: list[_ModuleRenderer] = []

    for obj, attr in names.vars.items():
        if isinstance(obj, Func):
            inner.append(_render_module(obj, attr.capitalize(), count))
            members[attr] = render_fcall_str(inner[-1].name, *inner[-1].params)
            params.extend(inner[-1].params)

        elif isinstance(obj, nn.Module):
            members[attr] = _module_code(obj)

        else:
            members[attr] = attr
            params.append(attr)

    return _ModuleRenderer(
        name=name, members=members, params=params, inner=inner, forward=forward
    )


def _module_code(module: nn.Module) -> str:
    """
    The `repr`. Except `Sequential`, whose `repr` is not python.

    E.g. `Dropout(p=0.1, inplace=False)`, `Sequential(ReLU(), Tanh())`.
    """

    if type(module) is nn.Sequential:
        return render_fcall_str("Sequential", *map(_module_code, module))

    return repr(module)


def _with_self(params: str) -> str:
    "`(x, y)` -> `(self, x, y)`, `()` -> `(self)`."
    if params.startswith("()"):
        return "(self" + params[1:]
    return "(self, " + params[1:]


@dcls.dataclass(frozen=True, slots=False)
class _StmtsRender:
    "Rendered python statements."

    body: list[str]
    "The statements."

    def __str__(self) -> str:
        "The statements' source code."
        return _stmts_renderer()(body=self.body)

    def __rich__(self):
        "The source code, highlighted for `rich`."
        return syntax.Syntax(str(self), lexer="py")


def _dedent(string: str):
    return textwrap.dedent(string.strip("\n"))


def _function_template():
    return _dedent("""
        def {{ name }}{{ param_list }}:
            {% for line in body %}
            {{ line }}
            {% endfor %}
""")


def _statements_template():
    return _dedent("""
        {% for line in body %}
        {{ line }}
        {% endfor %}
    """)


def _module_template():
    return _dedent("""
        class {{ name }}(nn.Module):
            def __init__(self{% for p in params %}, {{ p }}{% endfor %}):
                super().__init__()
                {% for name, code in members.items() %}
                self.{{ name }} = {{ code | indent(8) }}
                {% endfor %}

        {{ forward | indent(4, first=True) }}
    """)


def _py_env():
    "The j2 environment for rendering python source."

    return j2.Environment(
        autoescape=False,  # Python source, not HTML.
        undefined=j2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


@functools.cache
def _stmts_renderer():
    return _py_env().from_string(_statements_template()).render


@functools.cache
def _function_renderer():
    return _py_env().from_string(_function_template()).render


@functools.cache
def _module_renderer():
    return _py_env().from_string(_module_template()).render
