# Copyright (c) AIoWay Authors - All Rights Reserved

"Normalization layers."

import typing

from torch import nn

from aioway.ops import OpFunc, wrap_nn_op
from aioway.t import SeqTSpec, sized_tspec, strip_refine

from ._utils import observ_op
from .emitters import Emit, EmitKey, emitter_function
from .tspecs import family_of

__all__ = ["NormEmitter", "NormType", "layer_norm_emitter"]

type NormType = typing.Literal["instance", "batch"]


class NormEmitter(Emit[SeqTSpec, SeqTSpec]):
    norm_type: NormType
    "The type of normalization layer."

    ndim: typing.Literal[1, 2, 3] = 2
    "Non channel dims: 1d, 2d or 3d norm, a rule each."

    @property
    def key(self) -> EmitKey:
        tspec = sized_tspec(*[-1] * (self.ndim + 1))
        return EmitKey(strip_refine(tspec), strip_refine(tspec))

    def emit(self, observ: SeqTSpec, action: SeqTSpec, /) -> OpFunc:
        if observ != action or family_of(observ) != "float":
            return NotImplemented

        shape = observ.shape.torch()
        module = self._get_norm(len(shape) - 1, shape[0])
        return OpFunc(wrap_nn_op(module, observ_op()))

    def _get_norm(self, non_channel_ndim: int, num_features: int) -> nn.Module:
        klass = getattr(nn, f"{self.norm_type.capitalize()}Norm{non_channel_ndim}d")
        return klass(num_features=num_features)


@emitter_function(EmitKey(strip_refine(sized_tspec(-1)), strip_refine(sized_tspec(-1))))
def layer_norm_emitter(observ: SeqTSpec, action: SeqTSpec) -> OpFunc:
    if observ != action or family_of(observ) != "float":
        return NotImplemented

    return OpFunc(wrap_nn_op(nn.LayerNorm(observ.shape.torch()), observ_op()))
