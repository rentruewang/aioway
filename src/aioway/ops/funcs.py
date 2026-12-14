# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import inspect
import typing
from collections import abc as cabc

from torch import nn

from aioway._signs import (
    BoundArgs,
    CallParam,
    CallSign,
    DomainSign,
    call_sign,
    domain_param,
    domain_sign,
)
from aioway._utils import AnyDict, any_dict

from .domains import Domain, NotNullDomain
from .execs import OpExec, executor, set_executor
from .ops import Op, check_sub, strict_domain_mode
from .thunks import ModuleOp
from .vars import ValueOp
lazy from .codes import render_op_module

__all__ = ["OpFunc", "OpFuncModule", "OpFuncEnv", "FuncInputOp"]


class OpFunc:
    """
    The function kind for `Op`.

    It traces from an output node until `FuncInputOp`s are found,
    which is treated as part of the signature.

    The signature would then be defined by the `FuncInputOp`
    that are found in post order traversal.

    On `__call__`, that signature is bound to the `__call__(*args, **kwargs)`
    to produce the input, which is then fed to `OpFuncEnv` to execute.

    Use `module` for the `nn.Module` view (parameters, `state_dict`, etc.).
    """

    def __init__(self, output: Op, name: str = "<lambda>") -> None:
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
        Apply the function onto some `Op`s, merging into a bigger expression tree.

        Accepts the same signature as the `__call__` method, with `Op`s or values.
        An `Op` is checked statically (`check_sub`), a value is checked and wrapped in `ValueOp`.
        """

        bound = self.signature.bind(*args, **kwargs)
        params = self.__domain_sign__.params

        # The memo for replacement.
        memo: AnyDict[Op, Op] = any_dict()
        for node in self._input_ops():
            arg = bound[node.name]
            domain = params[node.name].annotation

            # Raise if strict.
            if isinstance(arg, Op):
                check_sub(arg.__domain__, domain, strict_domain_mode())
                memo[node] = arg

            # Allows directly wrapping values.
            else:
                domain.check(arg)
                memo[node] = ValueOp(arg)

        new = self.output.replace(memo)
        return type(self)(new, self.__name__)

    @property
    def _codes(self):
        return render_op_module(self)

    def _input_ops(self) -> list[FuncInputOp]:
        """
        All the `FuncInputOp`s, including equal copies sharing the same name.

        Raises:
            TypeError: if different parameters share the same name.
        """

        # Return all the input nodes. Since different nodes can have the same param,
        # ensure all input nodes with the same name are the same param,
        # so check against the first occurence of the name.
        first: dict[str, FuncInputOp] = {}
        inputs: list[FuncInputOp] = []

        for op in self._all_ops():
            if not isinstance(op, FuncInputOp):
                continue

            if op.name in first and first[op.name] != op:
                raise TypeError("Different parameters defined with the same name.")

            first.setdefault(op.name, op)
            inputs.append(op)

        return inputs

    @property
    def signature(self) -> CallSign:
        # One parameter per name, ordered by first appearance.
        params = {op.name: op.param for op in self._input_ops()}
        return call_sign(params.values())

    @property
    def __domain_sign__(self) -> DomainSign:
        "The signature in domains: `FuncInputOp.domain` per parameter, `output.__domain__` returned."

        domains = {op.name: op.domain for op in self._input_ops()}
        params = (
            domain_param(p.name, p.kind, default=p.default, annotation=domains[p.name])
            for p in self.signature.param_list
        )
        return domain_sign(params, return_annotation=self.output.__domain__)

    @property
    def output(self) -> Op[typing.Any]:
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
            op.net for op in func._all_ops() if isinstance(op, ModuleOp)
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

    def __call__(self, op: Op) -> typing.Any:
        # Mapping from `FuncInputOp` to a `ValueOp`.
        input_mapping: AnyDict[Op, Op] = any_dict()
        for sub_op in op.post_order():
            if not isinstance(sub_op, FuncInputOp):
                continue

            # Perform checks here.
            sub_op.domain.check(value := self.bounded[sub_op.name])
            input_mapping[sub_op] = ValueOp(value)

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


class FuncInputOp[T](Op[T]):
    param: CallParam
    "The parameter that is associated with the input."

    domain: Domain = dcls.field(default_factory=NotNullDomain)
    "The domain field."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        return []

    @typing.override
    def _infer_domain(self) -> Domain:
        return self.domain

    @property
    @typing.override
    def __deps__(self) -> tuple[()]:
        return ()

    @typing.override
    def execute(self) -> T:
        raise RuntimeError(
            "`FuncInputOp` is a placeholder, and never supposed to be called."
        )

    @property
    def name(self) -> str:
        return self.param.name
