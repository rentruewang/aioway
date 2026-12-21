# Copyright (c) AIoWay Authors - All Rights Reserved

from torch import nn

from aioway.ops import Op, ThunkOp, wrap_nn_op
from aioway.t import ItemTSpec, SeqTSpec, sized_tspec, strip_refine

from ._utils import Activation, linear_tree, observ_op
from .emitters import Emit, EmitKey, emitter_function
from .tspecs import family_of, range_of

__all__ = [
    "linear_regression",
    "ClfLogitHead",
    "MlpEmitter",
]


@emitter_function(EmitKey(strip_refine(sized_tspec(-1)), strip_refine(sized_tspec(-1))))
def linear_regression(observ: SeqTSpec, action: SeqTSpec) -> Op:
    """
    `Linear` from float to float.
    """

    if family_of(observ) != "float" or family_of(action) != "float":
        return NotImplemented

    in_shape, out_shape = observ.shape.torch(), action.shape.torch()
    return ThunkOp(linear_tree(observ_op(), in_shape, out_shape))


class ClfLogitHead(Emit[SeqTSpec, ItemTSpec]):
    "Emits a classification head."

    emitter: Emit
    "Emits a regression model."

    @property
    def key(self) -> EmitKey:
        return EmitKey(strip_refine(sized_tspec(-1)), strip_refine(ItemTSpec()))

    def emit(self, observ: SeqTSpec, action: ItemTSpec, /) -> Op:
        rng = range_of(action)

        if family_of(action) != "int" or rng is None:
            return NotImplemented

        first = self.emitter(observ, observ)

        if first is NotImplemented:
            return NotImplemented

        action_count = int(rng.high - rng.low + 1)

        flat = wrap_nn_op(nn.Flatten(), first.thunk(observ_op()))
        in_features = observ.shape.numel()
        return ThunkOp(wrap_nn_op(nn.Linear(in_features, action_count), flat))


class _MlpEmitter(Emit[SeqTSpec, SeqTSpec]):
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


class MlpEmitter(_MlpEmitter):
    """
    Emits `Linear`s with activations in between.
    """

    @property
    def key(self) -> EmitKey:
        return EmitKey(strip_refine(sized_tspec(-1)), strip_refine(sized_tspec(-1)))

    def emit(self, observ: SeqTSpec, action: SeqTSpec, /) -> Op:
        if family_of(observ) != "float" or family_of(action) != "float":
            return NotImplemented

        sizes = [observ.shape[-1], *self.hidden_sizes, action.shape[-1]]
        activation = Activation(self.activation).nn_type

        op = observ_op()

        for i, (in_feats, out_feats) in enumerate(zip(sizes[:-1], sizes[1:])):
            # Activations only in between `Linear`s.
            if i:
                op = wrap_nn_op(activation(), op)

            op = wrap_nn_op(nn.Linear(in_features=in_feats, out_features=out_feats), op)

        return ThunkOp(op)
