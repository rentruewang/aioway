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

from aioway._pytrees import keystr, tree_flatten_with_path
from aioway._signs import TSpecSign
from aioway._utils import AnyDict, any_dict
from aioway.ops.functions import Function, func_input_op, is_func_input_thunk
from aioway.ops.ops import Thunk

from .lhs import LHS_RULES, LhsItem
from .rhs import RHS_RULES, RhsItem

__all__ = ["CodeRender", "render_op_func", "render_op_module", "VarName"]


class CodeRender(typing.Protocol):
    "Rendered code, printable as text or with `rich`."

    def __str__(self) -> str:
        "The source code."

    def __rich__(self) -> typing.Any:
        "The source code, highlighted for `rich`."


def render_op_func(func: Function, name: str = "forward") -> CodeRender:
    "Render the `Function` as a python function."
    # No `modules`, there is no `self` in a plain function.
    return _FunctionRenderer(func=func, vars=VarName(), members=None, name=name)()


def render_op_module(func: Function, name: str = "Module") -> CodeRender:
    "Render the `Function` as an `nn.Module` class."
    vars = VarName()
    modules = VarName()

    forward = _FunctionRenderer(func=func, vars=vars, members=modules)()
    return _ModuleRenderer(
        name=name, modules=list(modules.vars.values()), forward=forward
    )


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


class _FunctionRenderer:
    """
    Render the `Function` as a python function.

    Tensors inside other objects (inputs or results) are named by their path,
    e.g. `tdict['a']`.
    """

    TYPE = str
    "The type of the rendered code."

    def __init__(
        self,
        func: Function,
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
    def func(self) -> Function:
        "The function to render."
        return self._func

    @property
    def ops(self) -> list[Thunk]:
        "All ops, linearly ordered (post order)."
        return list(self.func.output.post_order())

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

    modules: list[str]
    "The submodule names, set in `__init__`."

    forward: _FuncRender
    "The `forward` method, without `self`."

    def __str__(self) -> str:
        "The class's source code, with `self` added to `forward`."
        forward = _function_renderer()(
            name=self.forward.name,
            param_list=_with_self(str(self.forward.params)),
            body=self.forward.lines,
        )
        return _module_renderer()(name=self.name, modules=self.modules, forward=forward)

    def __rich__(self):
        "The source code, highlighted for `rich`."
        return syntax.Syntax(str(self), lexer="py")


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
            def __init__(self{% for m in modules %}, {{ m }}{% endfor %}):
                super().__init__()
                {% for m in modules %}
                self.{{ m }} = {{ m }}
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
