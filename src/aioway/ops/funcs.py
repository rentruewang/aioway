# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import functools
import inspect
import typing
from collections import abc as cabc

from torch import nn

from aioway._pytrees import tree_map_only
from aioway._signs import (
    BndArgs,
    Param,
    TSpecSign,
    tspec_param,
    tspec_sign,
)
from aioway.t import TSpec, any_tspec, not_null_tspec

from .ops import Op
from .thunks import Thunk, thunk, value_thunk
lazy from .codes import render_op_module

__all__ = [
    "Func",
    "FuncInputOp",
    "func_input_op",
    "is_func_input_thunk",
    "func_input_thunk",
    "func_from_thunk",
    "func_from_lines",
]


class Func(Op):
    """
    The function kind for `Thunk`.

    A list of lines, run in order, each exactly once. The last one is the return.
    Build it with `func_from_thunk` or `func_from_lines`.

    The signature is defined by the `FuncInputOp`s, in the order of the lines.

    The `Op`s of the lines are submodules (parameters, `state_dict`, etc.).
    """

    def __init__(
        self,
        lines: cabc.Iterable[Thunk],
        name: str = "<lambda>",
        returns: TSpec | None = None,
    ) -> None:
        if not isinstance(name, str):
            raise TypeError(f"`name` must be a string. Got {type(name)=}.")

        super().__init__()

        self._order = _LinearOrder(tuple(lines))
        self._name = name
        self._thunk_ops = nn.ModuleList(t.op for t in self.lines)

        self.returns = any_tspec() if returns is None else returns
        "The return tspec, checked on call."

        # Compute signature, may also raise errors.
        _ = self.__tspec_sign__

    @typing.override
    def forward(self, *args, **kwargs) -> typing.Any:
        bound = self.__tspec_sign__.bind(*args, **kwargs)
        scope = _LocalScope(self._order, bound)
        result = NOT_RUN = sentinel("Not run yet")

        for step in range(len(self.lines)):
            result = scope.execute(step)

        assert result is not NOT_RUN, "Function body is not empty."
        return result

    def __str__(self) -> str:
        return str(self._codes)

    def __rich__(self):
        return self._codes

    @property
    def __signature__(self) -> inspect.Signature:
        return self.__tspec_sign__.to_inspect()

    @property
    def __name__(self) -> str:
        return self._name

    @__name__.setter
    def __name__(self, name: str) -> None:
        self._name = name

    @property
    @typing.override
    def __tspec_sign__(self) -> TSpecSign:
        "`FuncInputOp.tspec` per parameter (one per name, by first appearance), `returns` for the return."

        inputs = {func_input_op(t).name: func_input_op(t) for t in self._input_thunks()}
        params = (
            tspec_param(
                i.param.name, i.param.kind, default=i.param.default, annotation=i.tspec
            )
            for i in inputs.values()
        )
        return tspec_sign(params, return_annotation=self.returns)

    def inline(self, *args, **kwargs) -> Thunk:
        """
        Apply the function onto some `Thunk`s, inlined into a bigger expression tree.

        Accepts the same signature as `forward`, with `Thunk`s or values.
        A `Thunk` is not checked, a value is checked and wrapped in a `ValueOp`.
        """

        sign = self.__tspec_sign__
        bound = sign.bind(*args, **kwargs)
        params = sign.params

        # The memo for replacement.
        memo: dict[Thunk, Thunk] = {}
        for node in self._input_thunks():
            name = func_input_op(node).name
            arg = bound[name]

            if isinstance(arg, Thunk):
                memo[node] = arg

            # Allows directly wrapping values.
            else:
                tspec = params[name].annotation
                tspec.assert_is_in(arg)
                memo[node] = value_thunk(arg)

        return self.output.replace(memo)

    @typing.override
    def apply(self, *args, **kwargs) -> typing.Self:
        "`inline`, as a function of the same name."

        lines = self.inline(*args, **kwargs).post_order()
        return type(self)(lines, self.__name__, self.returns)

    @property
    def _codes(self):
        return render_op_module(self)

    def _input_thunks(self) -> list[Thunk]:
        """
        All the `FuncInputOp` `Thunk`s, including equal copies sharing the same name.

        Raises:
            TypeError: if different parameters share the same name.
        """

        # Return all the input nodes. Since different nodes can have the same param,
        # ensure all input nodes with the same name are the same param,
        # so check against the first occurence of the name.
        first: dict[str, Thunk] = {}
        inputs: list[Thunk] = []

        for op in self.lines:
            if not is_func_input_thunk(op):
                continue

            input = func_input_op(op)

            if input.name in first and first[input.name].op != op.op:
                raise TypeError("Different parameters defined with the same name.")

            first.setdefault(input.name, op)
            inputs.append(op)

        return inputs

    @property
    def output(self) -> Thunk[typing.Any]:
        "The last line, the return."
        return self.lines[-1]

    @property
    def lines(self) -> tuple[Thunk, ...]:
        return self._order.lines


class FuncInputOp[T = typing.Any](Op[T]):
    "The placeholder of a function parameter, replaced by the bound value on call."

    def __init__(self, param: Param, tspec: TSpec | None = None) -> None:
        super().__init__()
        self.param = param
        self.tspec = not_null_tspec() if tspec is None else tspec

    @typing.override
    def forward(self) -> T:
        raise RuntimeError(
            "`FuncInputOp` is a placeholder, and never supposed to be called."
        )

    @property
    def name(self) -> str:
        return self.param.name


@dcls.dataclass(frozen=True)
class _LinearOrder:
    "The lines of a `Func`: each is there once, after its dependencies."

    lines: tuple[Thunk, ...]

    def __post_init__(self) -> None:
        if not self.lines:
            raise ValueError("A `Func` needs at least 1 line.")

        # Right now, it's a DAG before we generalize the graph.
        # Therefore, the dependencies must be seen already, and no self loop.
        seen: set[Thunk] = set()
        for idx, line in enumerate(self.lines):
            if not seen.issuperset(line.__deps__):
                raise ValueError(
                    f"Line {idx} reads a `Thunk` not in the lines before it."
                )

            if line in seen:
                raise ValueError(f"Line {idx} is in the list twice.")

            seen.add(line)

    def __len__(self) -> int:
        return len(self.lines)

    def expired(self, step: int) -> set[Thunk]:
        "The lines whose results are not read after line `step`."

        line = self.lines[step]
        return {t for t in (line, *line.__deps__) if self._deaths[t] == step}

    @functools.cached_property
    def _deaths(self) -> dict[Thunk, int]:
        "The last line reading each result, or the line itself if never read."

        return {
            used: idx
            for idx, line in enumerate(self.lines)
            for used in (line, *line.__deps__)
        }


@dcls.dataclass
class _LocalScope:
    "The results alive during 1 call of a `Func`, by their lines."

    order: _LinearOrder
    bound: BndArgs
    alive: dict[Thunk, typing.Any] = dcls.field(default_factory=dict)

    def execute(self, step: int) -> typing.Any:
        "Run line `step`, then drop the results not read after it."

        line = self.order.lines[step]
        # Saving result first as it might be freed.
        result = self.alive[line] = self._call(line)

        for dead in self.order.expired(step):
            del self.alive[dead]

        return result

    def _call(self, line: Thunk) -> typing.Any:
        # Look up by name.
        if is_func_input_thunk(line):
            return self.bound[func_input_op(line).name]

        # Get current saved data.
        filled = tree_map_only(Thunk, self.alive.__getitem__, line.bound)
        return line.op(*filled.args, **filled.kwargs)


# Utilities ====


def func_from_thunk(
    output: Thunk, name: str = "<lambda>", returns: TSpec | None = None
) -> Func:
    "The `Func` returning `output`, its `FuncInputOp`s are the parameters."
    return Func(output.post_order(), name, returns)


def func_from_lines(
    lines: cabc.Iterable[Thunk], name: str = "<lambda>", returns: TSpec | None = None
) -> Func:
    "Use `lines` as is, the last one is the return."
    return Func(lines, name, returns)


def func_input_thunk(param: Param, tspec: TSpec | None = None) -> Thunk:
    "The placeholder of `param`, as a `Thunk`."
    return thunk(FuncInputOp(param, tspec))


def is_func_input_thunk(thunk: Thunk) -> bool:
    "Whether `thunk` applies a `FuncInputOp`."
    return isinstance(thunk.op, FuncInputOp)


def func_input_op(thunk: Thunk) -> FuncInputOp:
    "The `FuncInputOp` that `thunk` applies."

    if isinstance(thunk.op, FuncInputOp):
        return thunk.op

    raise TypeError(f"Not a function input: {thunk}.")
