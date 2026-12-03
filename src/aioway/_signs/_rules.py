# Copyright (c) AIoWay Authors - All Rights Reserved

"`SignRule`, the rules `Sign.from_callable` tries, and the rules for `torch` callables."

import abc
import dataclasses as dcls
import inspect
import typing
from collections import abc as cabc

from torch import _ops, nn, overrides
from torch.fx import operator_schemas

from aioway.t import is_torch_function

from .signs import Sign

__all__ = ["SignRule", "AdHocSignRule", "sign_rules", "register_adhoc_signatures"]


class SignRule(abc.ABC):
    "Builds the signature of the callables it handles, see `Sign.from_callable`."

    @abc.abstractmethod
    def __call__(self, func: cabc.Callable, /) -> Sign: ...

    @abc.abstractmethod
    def handles(self, func: cabc.Callable, /) -> bool: ...

    def register_custom_signature(self) -> typing.Self:
        "Register this rule for `Sign.from_callable`, after the existing rules."

        _SIGN_RULES.append(self)
        return self


@typing.final
@dcls.dataclass(frozen=True)
class AdHocSignRule(SignRule):
    "A `SignRule` from 2 functions, e.g. `AdHocSignRule(lambda f: ..., lambda f: isinstance(f, ...))`."

    sign: cabc.Callable[[cabc.Callable], Sign]
    "Builds the signature, used by `__call__`."

    predicate: cabc.Callable[[cabc.Callable], bool]
    "Whether this rule handles the callable, used by `handles`."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> Sign:
        return self.sign(func)

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return self.predicate(func)


_SIGN_RULES: list[SignRule] = []
"The rules `Sign.from_callable` tries in order, before `inspect.signature`."


def sign_rules() -> cabc.Sequence[SignRule]:
    "The rules `Sign.from_callable` tries in order, read only. Use `SignRule.register_custom_signature` to add."

    return _SIGN_RULES


def register_adhoc_signatures(
    handles: cabc.Callable[[cabc.Callable], bool], /
) -> cabc.Callable[
    [cabc.Callable[[cabc.Callable], Sign]],
    cabc.Callable[[cabc.Callable], Sign],
]:
    "Register the decorated function as an `AdHocSignRule` for the callables that `handles` accepts."

    def deco(
        sign: cabc.Callable[[cabc.Callable], Sign],
    ) -> cabc.Callable[[cabc.Callable], Sign]:
        AdHocSignRule(sign, handles).register_custom_signature()
        return sign

    return deco



@typing.final
class _TorchBuiltinRule(SignRule):
    "Torch builtins are not inspectable, so we use the dummies."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> Sign:
        return Sign(inspect.signature(overrides.get_testing_overrides()[func]))

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return is_torch_function(func) and func in overrides.get_testing_overrides()


@typing.final
class _NnModuleRule(SignRule):
    "`nn.Module` uses the signature of `.forward`."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> Sign:
        assert isinstance(func, nn.Module)
        return Sign.from_nn_forward(func)

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return isinstance(func, nn.Module)


@typing.final
class _OpOverloadRule(SignRule):
    "`ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema."

    @typing.override
    def __call__(self, func: cabc.Callable, /) -> Sign:
        assert isinstance(func, _ops.OpOverload)
        signs = operator_schemas.get_signature_for_torch_op(func)
        assert isinstance(signs, list), signs
        sign = Sign(signs[0])

        # `torch.fx` renames `self` to `input`, undo it.
        if any(arg.name == "self" for arg in func._schema.arguments):
            sign = sign.rename(input="self")

        return sign

    @typing.override
    def handles(self, func: cabc.Callable, /) -> bool:
        return isinstance(func, _ops.OpOverload)


_TorchBuiltinRule().register_custom_signature()
_NnModuleRule().register_custom_signature()
_OpOverloadRule().register_custom_signature()
