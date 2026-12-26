# Copyright (c) AIoWay Authors - All Rights Reserved

from torch import nn

from aioway.ops import Op, ThunkOp, wrap_nn_op
from aioway.t import (
    TSpec,
    float_tensor_tspec,
    int_tensor_tspec,
    range_of,
    range_tspec,
    shape_of,
    shape_tspec,
)

from ._utils import Activation, linear_tree, observ_op
from .emitters import Emit, EmitKey, emitter_function

__all__ = ["linear_regression", "ClfLogitHeadEmit", "MlpEmit"]


@emitter_function(
    observ=float_tensor_tspec() & shape_tspec(),
    action=float_tensor_tspec() & shape_tspec(),
)
def linear_regression(observ: TSpec, action: TSpec) -> Op:
    """
    `Linear` from float to float.
    """

    ins = shape_of(observ)
    if ins is None or ins.ndim != 1:
        return NotImplemented

    outs = shape_of(action)
    if outs is None or outs.ndim != 1:
        return NotImplemented

    return ThunkOp(linear_tree(observ_op(), ins.torch(), outs.torch()))


class ClfLogitHeadEmit(Emit):
    "Emits a classification head."

    emitter: Emit
    "Emits a regression model."

    @property
    def key(self) -> EmitKey:
        return EmitKey(
            observ=float_tensor_tspec() & shape_tspec(),
            action=int_tensor_tspec() & range_tspec(),
        )

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        if (rng := range_of(action)) is None:
            return NotImplemented

        ins = shape_of(observ)
        if ins is None or ins.ndim != 1:
            return NotImplemented

        outs = shape_of(action)
        if outs is None or outs.ndim != 0:
            return NotImplemented

        first = self.emitter(observ, observ)

        if first is NotImplemented:
            return NotImplemented

        low, high = rng
        action_count = int(high - low + 1)

        flat = wrap_nn_op(nn.Flatten(), first.thunk(observ_op()))
        return ThunkOp(wrap_nn_op(nn.Linear(ins.numel(), action_count), flat))


class _MlpEmit(Emit):
    """
    Emits an MLP.
    """

    hidden_sizes: list[int]
    """
    The hidden sizes of MLP.
    """

    activation: str = "relu"
    """
    The activation to use.
    """


class MlpEmit(_MlpEmit):
    """
    Emits `Linear`s with activations in between.
    """

    @property
    def key(self) -> EmitKey:
        return EmitKey(
            observ=float_tensor_tspec() & shape_tspec(),
            action=float_tensor_tspec() & shape_tspec(),
        )

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        ins = shape_of(observ)
        if ins is None or ins.ndim != 1:
            return NotImplemented

        outs = shape_of(action)
        if outs is None or outs.ndim != 1:
            return NotImplemented

        sizes = [ins[0], *self.hidden_sizes, outs[0]]
        activation = Activation(self.activation).nn_type

        op = observ_op()

        for i, (in_feats, out_feats) in enumerate(zip(sizes[:-1], sizes[1:])):
            # Activations only in between `Linear`s.
            if i:
                op = wrap_nn_op(activation(), op)

            op = wrap_nn_op(nn.Linear(in_features=in_feats, out_features=out_feats), op)

        return ThunkOp(op)
