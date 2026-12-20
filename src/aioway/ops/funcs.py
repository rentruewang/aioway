# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import inspect
import typing

from torch import nn

from aioway._signs import (
    BoundArgs,
    CallParam,
    CallSign,
    TSpecSign,
    call_param,
    call_sign,
    tspec_param,
    tspec_sign,
)
from aioway.t import AnyTSpec, NotNullTSpec, TSpec

from .execs import OpExec, executor, set_executor
from .ops import Op, OpThunk, Thunk, ValueOp
from .thunks import ModuleThunk
lazy from .codes import render_op_module

__all__ = ["OpFunc", "OpFuncModule", "OpFuncEnv", "FuncInputOp", "func_input"]


class OpFunc:
    """
    The function kind for `Thunk`.

    It traces from an output node until `FuncInputOp` placeholders are found,
    which is treated as part of the signature.

    The signature would then be defined by the `FuncInputOp` placeholders
    that are found in post order traversal.

    On `__call__`, that signature is bound to the `__call__(*args, **kwargs)`
    to produce the input, which is then fed to `OpFuncEnv` to execute.

    Use `module` for the `nn.Module` view (parameters, `state_dict`, etc.).
    """

    def __init__(self, output: Thunk, name: str = "<lambda>") -> None:
        if not isinstance(name, str):
            raise TypeError(f"`name` must be a string. Got {type(name)=}.")

        self._output = output
        self._name = name

        # Compute signature, may also raise errors.
        _ = self.signature

    def __call__(self, *args, **kwargs) -> typing.Any:
        bound = self.signature.bind(*args, **kwargs)
        env = OpFuncEnv(bound)

        with set_executor(env):
            return self.output()

    def __str__(self) -> str:
        return str(self._codes)

    def __rich__(self):
        return self._codes

    @property
    def __signature__(self) -> inspect.Signature:
        return self.signature.to_inspect()

    @property
    def __name__(self) -> str:
        return self._name

    @__name__.setter
    def __name__(self, name: str) -> None:
        self._name = name

    def apply(self, *args, **kwargs) -> typing.Self:
        """
        Apply the function onto some `Thunk`s, merging into a bigger expression tree.

        Accepts the same signature as the `__call__` method, with `Thunk`s or values.
        A `Thunk` is not checked, a value is checked and wrapped in a `ValueOp`.
        """

        bound = self.signature.bind(*args, **kwargs)
        params = self.__tspec_sign__.params

        # The memo for replacement.
        memo: dict[Thunk, Thunk] = {}
        for node in self._input_ops():
            name = _inp(node).name
            arg = bound[name]
            tspec = params[name].annotation

            if isinstance(arg, Thunk):
                memo[node] = arg

            # Allows directly wrapping values.
            else:
                tspec.assert_is_in(arg)
                memo[node] = ValueOp(arg).thunk()

        new = self.output.replace(memo)
        return type(self)(new, self.__name__)

    @property
    def _codes(self):
        return render_op_module(self)

    def _input_ops(self) -> list[Thunk]:
        """
        All the `FuncInputOp` placeholders, including equal copies sharing the same name.

        Raises:
            TypeError: if different parameters share the same name.
        """

        # Return all the input nodes. Since different nodes can have the same param,
        # ensure all input nodes with the same name are the same param,
        # so check against the first occurence of the name.
        first: dict[str, Thunk] = {}
        inputs: list[Thunk] = []

        for op in self._all_ops():
            if (inp := _input_op(op)) is None:
                continue

            if inp.name in first and first[inp.name] != op:
                raise TypeError("Different parameters defined with the same name.")

            first.setdefault(inp.name, op)
            inputs.append(op)

        return inputs

    @property
    def signature(self) -> CallSign:
        # One parameter per name, ordered by first appearance.
        params = {_inp(op).name: _inp(op).param for op in self._input_ops()}
        return call_sign(params.values())

    @property
    def __tspec_sign__(self) -> TSpecSign:
        "The signature in tspecs: `FuncInputOp.tspec` per parameter, the return is not checked (`AnyTSpec`)."

        tspecs = {_inp(op).name: _inp(op).tspec for op in self._input_ops()}
        params = (
            tspec_param(p.name, p.kind, default=p.default, annotation=tspecs[p.name])
            for p in self.signature.param_list
        )
        return tspec_sign(params, return_annotation=AnyTSpec())

    @property
    def output(self) -> Thunk[typing.Any]:
        return self._output

    @property
    def module(self) -> OpFuncModule:
        "The `nn.Module` view, built from the current graph."
        return OpFuncModule(self)

    def _all_ops(self):
        yield from self.output.post_order()


class OpFuncModule(nn.Module):
    """
    The `nn.Module` view of `OpFunc`, for parameter visibility.

    Cheap to construct, registers the `nn.Module`s in the graph at construction.
    """

    def __init__(self, func: OpFunc) -> None:
        super().__init__()

        self.func = func
        self.module_list = nn.ModuleList(
            op.net for op in func._all_ops() if isinstance(op, ModuleThunk)
        )

    def forward(self, *args, **kwargs) -> typing.Any:
        return self.func(*args, **kwargs)


@dcls.dataclass(frozen=True)
class OpFuncEnv(OpExec):
    """
    The environment mapping that holds the function's input.
    """

    bounded: BoundArgs
    "The arguments that are bounded."

    fallback: OpExec = dcls.field(default_factory=executor)
    """
    The fallback executor to use.
    By default, use the "current default" at the time of init.
    """

    def __call__(self, op: Thunk) -> typing.Any:
        # Mapping from `FuncInputOp` placeholders to a `ValueOp`.
        input_mapping: dict[Thunk, Thunk] = {}
        for sub_op in op.post_order():
            if (inp := _input_op(sub_op)) is None:
                continue

            # Perform checks here.
            inp.tspec.assert_is_in(value := self.bounded[inp.name])
            input_mapping[sub_op] = ValueOp(value).thunk()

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


class FuncInputOp(Op):
    "A placeholder for the parameter `param`, never called."

    def __init__(self, param: CallParam, tspec: TSpec | None = None) -> None:
        super().__init__()
        self.param = param
        self.tspec = NotNullTSpec() if tspec is None else tspec

    def forward(self):
        raise RuntimeError(
            "`FuncInputOp` is a placeholder, and never supposed to be called."
        )

    @property
    def name(self) -> str:
        return self.param.name


def func_input(name: str, tspec: TSpec | None = None) -> Thunk:
    "The placeholder `Thunk` of a positional or keyword parameter `name`."

    return FuncInputOp(call_param(name), tspec).thunk()


def _input_op(thunk: Thunk) -> FuncInputOp | None:
    if isinstance(thunk, OpThunk) and isinstance(op := thunk.op, FuncInputOp):
        return op
    return None


def _inp(thunk: Thunk) -> FuncInputOp:
    assert (op := _input_op(thunk)) is not None, thunk
    return op
