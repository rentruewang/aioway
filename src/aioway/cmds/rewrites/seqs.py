# Copyright (c) AIoWay Authors - All Rights Reserved

"Unroll `nn.Sequential` into `Op`s, so rules can see the layers inside."

from torch import nn

from aioway._signs import call_param
from aioway.ops import FuncInputOp, Op, OpFunc, wrap_nn_op
from aioway.t import tensor_domain

__all__ = ["unroll_sequential"]


def unroll_sequential(seq: nn.Sequential, /) -> OpFunc:
    """
    The `OpFunc` of `seq`: a chain of layer `Op`s (by `wrap_nn`) on one input, `input`.

    Nested `nn.Sequential`s are unrolled too. Modules are shared with `seq`, not copied.
    """

    input = FuncInputOp(param=call_param("input"), domain=tensor_domain())
    return OpFunc(_unroll(seq, input))


def _unroll(seq: nn.Sequential, x: Op) -> Op:
    for module in seq:
        if isinstance(module, nn.Sequential):
            x = _unroll(module, x)
        else:
            x = wrap_nn_op(module, x)

    return x
