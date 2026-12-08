# Copyright (c) AIoWay Authors - All Rights Reserved

"Convert an `OpFunc` to a function: input `Op`s take `Dset`s, the output is a `Dset`."

from collections import abc as cabc

from aioway.io import OpDset
from aioway.ops import OpFunc

from .cmds import func_cmd

__all__ = ["op_cmd"]


@func_cmd()
def op_cmd(func: OpFunc) -> cabc.Callable[..., OpDset]:
    """
    The function of `func`, with the same name and signature.
    Each `Dset` argument is replaced by its batch (pytree replace), other arguments pass through.
    Calling it returns a lazy `OpDset`, use `OpDset.materialize` for the eager version.
    """

    def run(*args, **kwargs) -> OpDset:
        return OpDset(func, func.signature.bind(*args, **kwargs))

    run.__name__ = run.__qualname__ = func.__name__
    run.__doc__ = op_cmd.__doc__
    setattr(run, "__signature__", func.__signature__)
    return run
