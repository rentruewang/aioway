# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import inspect
import typing

from torch import nn

from aioway._signs import (
    BndArgs,
    Param,
    TSpecSign,
    tspec_param,
    tspec_sign,
)
from aioway.t import TSpec, any_tspec, not_null_tspec

from .execs import OpExec, executor, set_executor
from .ops import Op
from .thunks import Thunk, thunk, value_thunk
lazy from .codes import render_op_module

__all__ = [
    "Func",
    "FuncEnv",
    "FuncInputOp",
    "func_input_op",
    "is_func_input_thunk",
    "func_input_thunk",
    "func_from_thunk",
]


class Func(Op):
    """
    The function kind for `Thunk`.

    It traces from an output node until `FuncInputOp`s are found,
    which is treated as part of the signature.

    The signature would then be defined by the `FuncInputOp`
    that are found in post order traversal.

    On `__call__`, that signature is bound to the `__call__(*args, **kwargs)`
    to produce the input, which is then fed to `FuncEnv` to execute.

    The `Op`s in the tree are submodules (parameters, `state_dict`, etc.).
    """

    def __init__(
        self, output: Thunk, name: str = "<lambda>", returns: TSpec | None = None
    ) -> None:
        if not isinstance(name, str):
            raise TypeError(f"`name` must be a string. Got {type(name)=}.")

        super().__init__()
        self._output = output
        self._name = name
        self._thunk_ops = nn.ModuleList(t.op for t in output.post_order())
        self.returns = any_tspec() if returns is None else returns
        "The return tspec, checked on call."

        # Compute signature, may also raise errors.
        _ = self.__tspec_sign__

    @typing.override
    def forward(self, *args, **kwargs) -> typing.Any:
        bound = self.__tspec_sign__.bind(*args, **kwargs)
        env = FuncEnv(bound)

        with set_executor(env):
            return self.output()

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
            tspec = params[name].annotation

            if isinstance(arg, Thunk):
                memo[node] = arg

            # Allows directly wrapping values.
            else:
                tspec.assert_is_in(arg)
                memo[node] = value_thunk(arg)

        return self.output.replace(memo)

    @typing.override
    def apply(self, *args, **kwargs) -> typing.Self:
        "`inline`, as a function of the same name."

        return type(self)(self.inline(*args, **kwargs), self.__name__, self.returns)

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

        for op in self._all_thunks():
            if not is_func_input_thunk(op):
                continue

            input = func_input_op(op)

            if input.name in first and first[input.name] != op:
                raise TypeError("Different parameters defined with the same name.")

            first.setdefault(input.name, op)
            inputs.append(op)

        return inputs

    @property
    def output(self) -> Thunk[typing.Any]:
        return self._output

    def _all_thunks(self):
        yield from self.output.post_order()


@dcls.dataclass(frozen=True)
class FuncEnv(OpExec):
    """
    The environment mapping that holds the function's input.
    """

    bounded: BndArgs
    "The arguments that are bounded."

    fallback: OpExec = dcls.field(default_factory=executor)
    """
    The fallback executor to use.
    By default, use the "current default" at the time of init.
    """

    def __call__(self, op: Thunk) -> typing.Any:
        # Mapping from `FuncInputOp` to a `ValueOp`.
        input_mapping: dict[Thunk, Thunk] = {}
        for sub_op in op.post_order():
            if not is_func_input_thunk(sub_op):
                continue

            input = func_input_op(sub_op)
            input_mapping[sub_op] = value_thunk(self.bounded[input.name])

        # Replace placeholder with concrete values.
        replaced = op.replace(input_mapping)

        with set_executor(self.fallback):
            return replaced()

    def __len__(self) -> int:
        return len(self.bounded)

    def __getitem__(self, key: str) -> typing.Any:
        return self.bounded[key]

    def __iter__(self):
        return iter(self.bounded.arguments)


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


# Utilities ====


def func_from_thunk(
    output: Thunk, name: str = "<lambda>", returns: TSpec | None = None
) -> Func:
    "The `Func` returning `output`, its `FuncInputOp`s are the parameters."
    return Func(output, name, returns)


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
