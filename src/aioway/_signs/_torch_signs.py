# Copyright (c) AIoWay Authors - All Rights Reserved

"`SignRule`s for `torch` callables, registered on import."

import inspect
import typing
from collections import abc as cabc

from torch import _ops, nn, overrides
from torch.fx import operator_schemas

from aioway.t import is_torch_function

from .signs import Sign, SignRule, register_custom_signature

__all__: list[str] = []


@typing.final
class _TorchBuiltinRule(SignRule):
    "Torch builtins are not inspectable, so we use the dummies."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> inspect.Signature:
        return inspect.signature(overrides.get_testing_overrides()[func])

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return is_torch_function(func) and func in overrides.get_testing_overrides()


@typing.final
class _NnModuleRule(SignRule):
    "`nn.Module` uses the signature of `.forward`."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> inspect.Signature:
        assert isinstance(func, nn.Module)
        return Sign.from_nn_forward(func).to_inspect()

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return isinstance(func, nn.Module)


@typing.final
class _OpOverloadRule(SignRule):
    "`ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> inspect.Signature:
        assert isinstance(func, _ops.OpOverload)
        signs = operator_schemas.get_signature_for_torch_op(func)
        assert isinstance(signs, list), signs
        sign = Sign(signs[0])

        # `torch.fx` renames `self` to `input`, undo it.
        if any(arg.name == "self" for arg in func._schema.arguments):
            sign = sign.rename(input="self")

        return sign.to_inspect()

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return isinstance(func, _ops.OpOverload)


register_custom_signature(_TorchBuiltinRule())
register_custom_signature(_NnModuleRule())
register_custom_signature(_OpOverloadRule())
