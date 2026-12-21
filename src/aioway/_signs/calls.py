# Copyright (c) AIoWay Authors - All Rights Reserved

"The signature (`Sign`) of a callable: `SIGN_RULES`, else `inspect`. Types unchecked."

import inspect
from collections import abc as cabc

from torch import overrides
from torch.fx import operator_schemas

from aioway._utils import SeqRuleList, seq_rule_list
from aioway.t import is_op_overload, is_torch_function

from .signs import Param, Sign

__all__ = [
    "sign_from_callable",
    "sign_from_names",
    "SIGN_RULES",
    "register_adhoc_signatures",
]


def sign_from_callable(func: cabc.Callable) -> Sign:
    "Create the signature with `SIGN_RULES`, else `inspect`."

    if (sign := SIGN_RULES(func)) is None:
        return Sign.from_inspect(inspect.signature(func))

    return sign


def sign_from_names(names: cabc.Iterable[str]) -> Sign:
    "Create the signature from input parameter names."

    return Sign(tuple(Param(name) for name in names))


SIGN_RULES: SeqRuleList[cabc.Callable, Sign] = seq_rule_list()
"The rules `sign_from_callable` tries in order, before `inspect.signature`."


def register_adhoc_signatures[F: cabc.Callable](
    handles: cabc.Callable[[cabc.Callable], bool],
) -> cabc.Callable[[F], F]:
    """
    Use the decorated stub's signature for the callables that `handles` accepts.

    >>> @register_adhoc_signatures(lambda f: f is some_func)
    ... def _(x, y, /, *, z=1): ...
    """

    def decorator(stub: F) -> F:
        sign = sign_from_callable(stub)
        SIGN_RULES.register(handles)(lambda _: sign)
        return stub

    return decorator


def _is_torch_builtin(func: cabc.Callable) -> bool:
    return is_torch_function(func) and func in overrides.get_testing_overrides()


# Torch builtins are not inspectable, so use the testing overrides' dummies.
@SIGN_RULES.register(_is_torch_builtin)
def _torch_builtin_sign(func: cabc.Callable) -> Sign:
    return Sign.from_inspect(inspect.signature(overrides.get_testing_overrides()[func]))


# `ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema.
@SIGN_RULES.register(is_op_overload)
def _op_overload_sign(op: cabc.Callable) -> Sign:
    assert is_op_overload(op), op
    signs = operator_schemas.get_signature_for_torch_op(op)
    assert isinstance(signs, list), signs
    sign = Sign.from_inspect(signs[0])

    # `torch.fx` renames `self` to `input`, undo it.
    if any(arg.name == "self" for arg in op._schema.arguments):
        sign = sign.rename(input="self")

    return sign
