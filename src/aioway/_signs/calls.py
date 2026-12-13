# Copyright (c) AIoWay Authors - All Rights Reserved

"`Sign` annotated with types: the signature of a function."

import inspect
import typing
from collections import abc as cabc

from torch import overrides
from torch.fx import operator_schemas

from aioway._utils import SeqRuleList, seq_rule_list
from aioway.t import is_op_overload, is_torch_function

from .signs import EMPTY, BoundArgs, Param, ParamKind, Sign, check_annots

__all__ = [
    "CallParam",
    "CallSign",
    "CallBoundArgs",
    "call_param",
    "call_sign",
    "call_sign_from_callable",
    "call_sign_from_names",
    "SIGN_RULES",
    "register_adhoc_signatures",
]


class CallParam(Param[type]):
    "A `Param` annotated with types."

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.annotation], domain=False)


class CallSign(Sign[type]):
    "A `Sign` annotated with types."

    PARAM_TYPE = CallParam

    def __post_init__(self) -> None:
        super().__post_init__()
        check_annots([self.return_annotation], domain=False)

    @classmethod
    @typing.override
    def _bound(cls) -> type[CallBoundArgs]:
        return CallBoundArgs


class CallBoundArgs(BoundArgs[type]):
    "A `BoundArgs` of a `CallSign`."

    SIGN_TYPE = CallSign

    def __post_init__(self) -> None:
        super().__post_init__()

        if not isinstance(self.sign, CallSign):
            raise TypeError(f"Expected `CallSign`, got {type(self.sign)=}.")


def call_param(
    name: str,
    kind: ParamKind = ParamKind.POSITIONAL_OR_KEYWORD,
    *,
    default: typing.Any = EMPTY,
    annotation: type = EMPTY,
) -> CallParam:
    return CallParam(name, kind, default=default, annotation=annotation)


def call_sign(
    param_list: cabc.Iterable[CallParam] = (), *, return_annotation: type = EMPTY
) -> CallSign:
    return CallSign(tuple(param_list), return_annotation=return_annotation)


def call_sign_from_callable(func: cabc.Callable) -> CallSign:
    "Create the signature with `SIGN_RULES`, else `inspect`."

    if (sign := SIGN_RULES(func)) is None:
        return CallSign.from_inspect(inspect.signature(func))

    return sign


def call_sign_from_names(names: cabc.Iterable[str]) -> CallSign:
    "Create the signature from input parameter names."

    return call_sign(call_param(name) for name in names)


SIGN_RULES: SeqRuleList[cabc.Callable, CallSign] = seq_rule_list()
"The rules `call_sign_from_callable` tries in order, before `inspect.signature`."


def register_adhoc_signatures[F: cabc.Callable](
    handles: cabc.Callable[[cabc.Callable], bool],
) -> cabc.Callable[[F], F]:
    """
    Use the decorated stub's signature for the callables that `handles` accepts.

    >>> @register_adhoc_signatures(lambda f: f is some_func)
    ... def _(x, y, /, *, z=1): ...
    """

    def decorator(stub: F) -> F:
        sign = call_sign_from_callable(stub)
        SIGN_RULES.register(handles)(lambda _: sign)
        return stub

    return decorator


def _is_torch_builtin(func: cabc.Callable) -> bool:
    return is_torch_function(func) and func in overrides.get_testing_overrides()


# Torch builtins are not inspectable, so use the testing overrides' dummies.
@SIGN_RULES.register(_is_torch_builtin)
def _torch_builtin_sign(func: cabc.Callable) -> CallSign:
    return CallSign.from_inspect(
        inspect.signature(overrides.get_testing_overrides()[func])
    )


# `ops.aten.*` take `*args, **kwargs` in python, the real signature is in the schema.
@SIGN_RULES.register(is_op_overload)
def _op_overload_sign(op: cabc.Callable) -> CallSign:
    assert is_op_overload(op), op
    signs = operator_schemas.get_signature_for_torch_op(op)
    assert isinstance(signs, list), signs
    sign = CallSign.from_inspect(signs[0])

    # `torch.fx` renames `self` to `input`, undo it.
    if any(arg.name == "self" for arg in op._schema.arguments):
        sign = sign.rename(input="self")

    return sign
