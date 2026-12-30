# Copyright (c) AIoWay Authors - All Rights Reserved

"Commands of `aioway.cc`."

from collections import abc as cabc

from aioway.cc import Rewrite, emit
from aioway.io import OpDset
from aioway.ops import Func, Op, func_from_thunk
from aioway.t import TSpec

from .cmds import func_cmd

__all__ = ["op_cmd", "emit_one", "rewrite"]


@func_cmd()
def op_cmd(func: Func) -> cabc.Callable[..., OpDset]:
    """
    The function of `func`, with the same name and signature.
    Each `Dset` argument is replaced by its batch (pytree replace), other arguments pass through.
    Calling it returns a lazy `OpDset`, use `OpDset.materialize` for the eager version.
    """

    def run(*args, **kwargs) -> OpDset:
        return OpDset(func, func.__tspec_sign__.bind(*args, **kwargs))

    run.__name__ = run.__qualname__ = func.__name__
    run.__doc__ = op_cmd.__doc__
    setattr(run, "__signature__", func.__signature__)
    return run


@func_cmd()
def emit_one(observ: TSpec, action: TSpec) -> Op:
    """
    A convenient wrapper to only emit the first target found.
    """

    for func in emit(observ, action):
        return func

    raise ValueError(f"No candidate found for {observ=} and {action=}.")


@func_cmd()
def rewrite(model: Func, /, *, using: Rewrite) -> Func:
    """
    Adaptor for `Rewrite`.

    A `LookupError` would be raised if the rule applies nowhere.
    """

    if (output := using(model.output)) is NotImplemented:
        raise LookupError(f"{using} applies nowhere.")

    return func_from_thunk(output, model.__name__)
