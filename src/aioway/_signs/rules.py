# Copyright (c) AIoWay Authors - All Rights Reserved

"The extensible rules computing `Sign.from_callable`."

import abc
import dataclasses as dcls
import inspect
import typing
from collections import abc as cabc

from torch import overrides
from torch.fx import operator_schemas

from aioway._utils import Rule
from aioway.t import is_op_overload, is_torch_function

from .signs import Sign

__all__ = [
    "SIGN_RULES",
    "SignRule",
    "AdHocSignRule",
    "TorchBuiltinRule",
    "OpOverloadRule",
    "register_adhoc_signatures",
]

SIGN_RULES: cabc.MutableSequence[SignRule] = []
"The rules `Sign.from_callable` tries in order, the first handling a callable wins."


class SignRule(Rule[cabc.Callable, Sign], abc.ABC):
    "Computes the `Sign` of the callables it `handles`."

    def register(self) -> typing.Self:
        "Append to `SIGN_RULES`."

        SIGN_RULES.append(self)
        return self


@dcls.dataclass(frozen=True)
class AdHocSignRule(SignRule):
    "A fixed `sign` for the callables matching `predicate`."

    sign: Sign
    predicate: cabc.Callable[[cabc.Callable], bool]

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> Sign:
        return self.sign

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return self.predicate(item)


class TorchBuiltinRule(SignRule):
    "Torch builtins are not inspectable, so use the testing overrides' dummies."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> Sign:
        return Sign(inspect.signature(overrides.get_testing_overrides()[item]))

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_torch_function(item) and item in overrides.get_testing_overrides()


class OpOverloadRule(SignRule):
    "`ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema."

    @typing.override
    def __call__(self, item: cabc.Callable, /) -> Sign:
        assert is_op_overload(item), item
        signs = operator_schemas.get_signature_for_torch_op(item)
        assert isinstance(signs, list), signs
        sign = Sign(signs[0])

        # `torch.fx` renames `self` to `input`, undo it.
        if any(arg.name == "self" for arg in item._schema.arguments):
            sign = sign.rename(input="self")

        return sign

    @typing.override
    def handles(self, item: cabc.Callable, /) -> bool:
        return is_op_overload(item)


def register_adhoc_signatures[F: cabc.Callable](
    handles: cabc.Callable[[cabc.Callable], bool],
) -> cabc.Callable[[F], F]:
    """
    Use the decorated stub's signature for the callables that `handles` accepts.

    >>> @register_adhoc_signatures(lambda f: f is some_func)
    ... def _(x, y, /, *, z=1): ...
    """

    def decorator(stub: F) -> F:
        AdHocSignRule(sign=Sign(inspect.signature(stub)), predicate=handles).register()
        return stub

    return decorator


TorchBuiltinRule().register()
OpOverloadRule().register()
