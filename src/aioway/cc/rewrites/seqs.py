# Copyright (c) AIoWay Authors - All Rights Reserved

"Unroll `nn.Sequential` into `Thunk`s, so rules can see the layers inside."

from torch import nn

from aioway._signs import call_param
from aioway.ops import OpFunc, Thunk, func_input_thunk, wrap_nn_op
from aioway.t import tensor_tspec

__all__ = ["unroll_sequential"]


def unroll_sequential(seq: nn.Sequential, /) -> OpFunc:
    """
    The `OpFunc` of `seq`: a chain of layer `Thunk`s (by `wrap_nn`) on one input, `input`.

    Nested `nn.Sequential`s are unrolled too. Modules are shared with `seq`, not copied.
    """

    input = func_input_thunk(call_param("input"), tensor_tspec())
    return OpFunc(_unroll(seq, input))


def _unroll(seq: nn.Sequential, x: Thunk) -> Thunk:
    for module in seq:
        if isinstance(module, nn.Sequential):
            x = _unroll(module, x)
        else:
            x = wrap_nn_op(module, x)

    return x
