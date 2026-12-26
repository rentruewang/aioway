# Copyright (c) AIoWay Authors - All Rights Reserved

"Normalization layers."

import typing

from torch import nn

from aioway.ops import Op, ThunkOp, wrap_nn_op
from aioway.t import TSpec, float_tensor_tspec, shape_of, shape_tspec

from ._utils import observ_op
from .emitters import Emit, EmitKey, emitter_function

__all__ = ["NormEmit", "NormType", "layer_norm_emit"]

type NormType = typing.Literal["instance", "batch"]


class NormEmit(Emit):
    norm_type: NormType
    "The type of normalization layer."

    ndim: typing.Literal[1, 2, 3] = 2
    "Non channel dims: 1d, 2d or 3d norm, a rule each."

    @property
    def key(self) -> EmitKey:
        return EmitKey(
            observ=float_tensor_tspec() & shape_tspec(),
            action=float_tensor_tspec() & shape_tspec(),
        )

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        if observ != action:
            return NotImplemented

        shape = shape_of(observ)
        if shape is None or shape.ndim != self.ndim + 1:
            return NotImplemented

        module = self._get_norm(self.ndim, shape[0])
        return ThunkOp(wrap_nn_op(module, observ_op()))

    def _get_norm(self, non_channel_ndim: int, num_features: int) -> nn.Module:
        klass = getattr(nn, f"{self.norm_type.capitalize()}Norm{non_channel_ndim}d")
        return klass(num_features=num_features)


@emitter_function(
    observ=float_tensor_tspec() & shape_tspec(),
    action=float_tensor_tspec() & shape_tspec(),
)
def layer_norm_emit(observ: TSpec, action: TSpec) -> Op:
    if observ != action:
        return NotImplemented

    shape = shape_of(observ)
    if shape is None or shape.ndim != 1:
        return NotImplemented

    return ThunkOp(wrap_nn_op(nn.LayerNorm(shape.torch()), observ_op()))
