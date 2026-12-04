# Copyright (c) AIoWay Authors - All Rights Reserved

"The extensible rules computing `Sign.from_callable`."

import inspect
from collections import abc as cabc

from torch import overrides
from torch.fx import operator_schemas

from aioway._utils import AdHocRule, Rule, RuleList
from aioway.t import is_op_overload, is_torch_function

from .signs import Sign

__all__ = ["SIGN_RULES", "SignRule", "register_adhoc_signatures"]

type SignRule = Rule[cabc.Callable, Sign]

SIGN_RULES: RuleList[cabc.Callable, Sign] = RuleList()
"The rules `Sign.from_callable` tries in order, before `inspect.signature`."


def register_adhoc_signatures[F: cabc.Callable](
    handles: cabc.Callable[[cabc.Callable], bool],
) -> cabc.Callable[[F], F]:
    """
    Use the decorated stub's signature for the callables that `handles` accepts.

    >>> @register_adhoc_signatures(lambda f: f is some_func)
    ... def _(x, y, /, *, z=1): ...
    """

    def decorator(stub: F) -> F:
        sign = Sign.from_callable(stub)
        SIGN_RULES.append(AdHocRule(handles, lambda _: sign))
        return stub

    return decorator


def _is_torch_builtin(func: cabc.Callable) -> bool:
    return is_torch_function(func) and func in overrides.get_testing_overrides()


def _torch_builtin_sign(func: cabc.Callable) -> Sign:
    return Sign(inspect.signature(overrides.get_testing_overrides()[func]))


def _op_overload_sign(op: cabc.Callable) -> Sign:
    assert is_op_overload(op), op
    signs = operator_schemas.get_signature_for_torch_op(op)
    assert isinstance(signs, list), signs
    sign = Sign(signs[0])

    # `torch.fx` renames `self` to `input`, undo it.
    if any(arg.name == "self" for arg in op._schema.arguments):
        sign = sign.rename(input="self")

    return sign


# Torch builtins are not inspectable, so use the testing overrides' dummies.
SIGN_RULES.append(AdHocRule(_is_torch_builtin, _torch_builtin_sign))

# `ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema.
SIGN_RULES.append(AdHocRule(is_op_overload, _op_overload_sign))
