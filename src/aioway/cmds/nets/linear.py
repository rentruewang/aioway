# Copyright (c) AIoWay Authors - All Rights Reserved

from torch import nn

from aioway.ops import OpFunc, wrap_nn_op
from aioway.ops import ItemDomain, SeqDomain

from ._utils import Activation, linear_tree, observ_op
from .domains import family_of, range_of
from .emitters import Emitter, EmitterLike, emitter_function

__all__ = [
    "linear_regression",
    "ClfLogitHead",
    "MlpEmitter",
]


@emitter_function
def linear_regression(observ: SeqDomain, action: SeqDomain) -> OpFunc:
    """
    `Linear` from float to float.
    """

    if family_of(observ) != "float" or family_of(action) != "float":
        return NotImplemented

    in_shape, out_shape = observ.shape.torch(), action.shape.torch()
    return OpFunc(linear_tree(observ_op(), in_shape, out_shape))


class ClfLogitHead(Emitter[SeqDomain, ItemDomain]):
    "Emits a classification head."

    emitter: EmitterLike
    "Emits a regression model."

    def emit(self, observ: SeqDomain, action: ItemDomain, /) -> OpFunc:
        rng = range_of(action)

        if family_of(action) != "int" or rng is None:
            return NotImplemented

        first = self.emitter(observ, observ)

        if first is NotImplemented:
            return NotImplemented

        action_count = int(rng.high - rng.low + 1)

        flat = wrap_nn_op(nn.Flatten(), first.output)
        in_features = observ.shape.numel()
        return OpFunc(wrap_nn_op(nn.Linear(in_features, action_count), flat))


class _MlpEmitter(Emitter[SeqDomain, SeqDomain]):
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

    def emit(self, observ: SeqDomain, action: SeqDomain, /) -> OpFunc:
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

        return OpFunc(op)
