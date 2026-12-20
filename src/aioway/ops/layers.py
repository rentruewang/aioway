# Copyright (c) AIoWay Authors - All Rights Reserved

"The adaptors for `nn.*`. Split into 2 types: losses and unary."

import abc
import typing

from torch import nn

from .ops import OpThunk, Thunk
from .scores import ScoreOp
from .thunks import ModuleOp

__all__ = ["SupportedModuleOp", "wrap_nn_op"]

_SUPPORT_NN_TO_OP: dict[type[nn.Module], type[SupportedModuleOp[typing.Any]]] = {}
"`nn.Module` type -> the `Op` type that supports it, registered by `SUPPORTS`."

# Type categories for `nn.*` ====

ACTIVATIONS: tuple[type[nn.Module], ...] = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.PReLU,
    nn.RReLU,
    nn.ELU,
    nn.CELU,
    nn.SELU,
    nn.GELU,
    nn.SiLU,
    nn.Mish,
    nn.Sigmoid,
    nn.Tanh,
    nn.Hardtanh,
    nn.Hardsigmoid,
    nn.Hardswish,
    nn.Hardshrink,
    nn.Softshrink,
    nn.Tanhshrink,
    nn.Softsign,
    nn.Softplus,
    nn.LogSigmoid,
    nn.Threshold,
    nn.Softmax2d,
)
"Activations, the output has the input's shape."

DROPOUTS: tuple[type[nn.Module], ...] = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
)
"Dropouts."

NORMS: tuple[type[nn.Module], ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.LazyBatchNorm1d,
    nn.LazyBatchNorm2d,
    nn.LazyBatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LazyInstanceNorm1d,
    nn.LazyInstanceNorm2d,
    nn.LazyInstanceNorm3d,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.RMSNorm,
    nn.LocalResponseNorm,
    nn.CrossMapLRN2d,
)
"Normalizations."

ENCODERS: tuple[type[nn.Module], ...] = (
    nn.TransformerEncoderLayer,
    nn.TransformerEncoder,
)
"Transformer encoders, `[B, L, D] -> [B, L, D]`."

SOFTMAXES: tuple[type[nn.Module], ...] = nn.Softmax, nn.Softmin, nn.LogSoftmax
"Softmaxes along `dim`."

LINEARS: tuple[type[nn.Module], ...] = nn.Linear, nn.LazyLinear, nn.GLU
"Linear layers, only the last dimension changes."

VIEWS: tuple[type[nn.Module], ...] = nn.Flatten, nn.Unflatten
"Views in another shape."

EMBEDDINGS: tuple[type[nn.Module], ...] = (nn.Embedding,)
"Embeddings, ids to features."

CONVS: tuple[type[nn.Module], ...] = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)
"Convolutions, `Lazy*` are subclasses."

POOLS: tuple[type[nn.Module], ...] = (
    nn.MaxPool1d,
    nn.MaxPool2d,
    nn.MaxPool3d,
    nn.AvgPool1d,
    nn.AvgPool2d,
    nn.AvgPool3d,
    nn.LPPool1d,
    nn.LPPool2d,
    nn.LPPool3d,
    nn.AdaptiveAvgPool1d,
    nn.AdaptiveAvgPool2d,
    nn.AdaptiveAvgPool3d,
    nn.AdaptiveMaxPool1d,
    nn.AdaptiveMaxPool2d,
    nn.AdaptiveMaxPool3d,
    nn.FractionalMaxPool2d,
    nn.FractionalMaxPool3d,
)
"Poolings."

PADS: tuple[type[nn.Module], ...] = (
    nn.ConstantPad1d,
    nn.ConstantPad2d,
    nn.ConstantPad3d,
    nn.ReflectionPad1d,
    nn.ReflectionPad2d,
    nn.ReflectionPad3d,
    nn.ReplicationPad1d,
    nn.ReplicationPad2d,
    nn.ReplicationPad3d,
    nn.CircularPad1d,
    nn.CircularPad2d,
    nn.CircularPad3d,
)
"Paddings, `ZeroPad*` are subclasses of `ConstantPad*`."

RESIZES: tuple[type[nn.Module], ...] = (
    nn.Upsample,
    nn.PixelShuffle,
    nn.PixelUnshuffle,
    nn.ChannelShuffle,
)
"Resizing and shuffling, `Upsampling*2d` are subclasses of `Upsample`."
SAME_SHAPE_LOSSES: tuple[type[nn.Module], ...] = (
    nn.MSELoss,
    nn.L1Loss,
    nn.HuberLoss,
    nn.SmoothL1Loss,
    nn.PoissonNLLLoss,
    nn.KLDivLoss,
    nn.BCELoss,
    nn.BCEWithLogitsLoss,
    nn.SoftMarginLoss,
    nn.HingeEmbeddingLoss,
    nn.MultiLabelSoftMarginLoss,
)
"Losses of `(float, float)`, same shapes."

CLASS_LOSSES: tuple[type[nn.Module], ...] = (
    nn.CrossEntropyLoss,
    nn.NLLLoss,
    nn.MultiMarginLoss,
)

"Losses of `(float logits, int classes)`, classes on dim 1."


# Base class ====


class SupportedModuleOp[M: nn.Module = nn.Module](ModuleOp[M], abc.ABC):
    """
    A `ModuleOp` that only accepts the `nn.Module` types in `SUPPORTS`.

    Subclasses defining `SUPPORTS` are registered for `wrap_nn_op`.
    """

    SUPPORTS: typing.ClassVar[tuple[type[nn.Module], ...]]
    "The `nn.Module` types this `Op` accepts, checked on instantiation."

    def __init__(self, func: M) -> None:
        if not isinstance(func, self.SUPPORTS):
            raise TypeError(f"{type(self).__name__} does not support {type(func)}.")

        super().__init__(func)

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        for nn_type in cls.__dict__.get("SUPPORTS", ()):
            if nn_type in _SUPPORT_NN_TO_OP:
                raise TypeError(
                    f"{nn_type} is already supported by {_SUPPORT_NN_TO_OP[nn_type]}."
                )

            _SUPPORT_NN_TO_OP[nn_type] = cls


def wrap_nn_op(module: nn.Module, /, *inputs: Thunk) -> OpThunk:
    """
    Apply `module` on `inputs`, lazily, with the `Op` that supports it.

    The closest registered base class of `module` is used, e.g. `nn.ZeroPad2d` by `nn.ConstantPad2d`.
    """

    for nn_type in type(module).__mro__:
        if nn_type in _SUPPORT_NN_TO_OP:
            return _SUPPORT_NN_TO_OP[nn_type](module).thunk(*inputs)

    raise TypeError(f"No `Op` supports {type(module)}.")


# Unary ====


class LinearOp(SupportedModuleOp):
    """
    A linear layer: `(input: float tensor) -> float tensor`.

    E.g. `nn.Linear`, `nn.GLU`.
    """

    SUPPORTS = LINEARS


class SameShapeOp(SupportedModuleOp):
    """
    A `torch.nn` layer whose output has the input's shape:
    `(input: float tensor) -> float tensor`.

    E.g. `nn.Dropout`, `nn.LayerNorm`, `nn.BatchNorm1d`, `nn.ReLU`.
    """

    SUPPORTS = ACTIVATIONS + DROPOUTS + NORMS + ENCODERS


class ViewOp(SupportedModuleOp):
    """
    A `torch.nn` layer that views the input in another shape, values unchanged:
    `(input: tensor) -> tensor`.

    E.g. `nn.Flatten`, `nn.Unflatten`.
    """

    SUPPORTS = VIEWS


class EmbeddingOp(SupportedModuleOp[nn.Embedding]):
    """
    A `nn.Embedding`: `(input: int tensor) -> float tensor`.
    """

    SUPPORTS = EMBEDDINGS


class SoftmaxOp(SupportedModuleOp[nn.Softmax | nn.Softmin | nn.LogSoftmax]):
    """
    A `nn.Softmax`, `nn.Softmin` or `nn.LogSoftmax`: `(input: float tensor) -> float tensor`,
    where the output (`exp` of it for `nn.LogSoftmax`) sums to 1 along `dim`.
    """

    SUPPORTS = SOFTMAXES

    @property
    def dim(self) -> int | None:
        "The dimension that sums to 1."
        return self.func.dim


class GridLayerOp(SupportedModuleOp):
    """
    A convolution, pooling, padding or upsampling layer:
    `(input: float grid) -> float grid`.

    A grid is N-D: a list (1D), a list of lists (2D), and so on,
    e.g. `nn.Conv2d`, `nn.MaxPool1d`, `nn.ZeroPad2d`, `nn.Upsample`.
    """

    SUPPORTS = CONVS + POOLS + PADS + RESIZES


# Losses ====


class _LossOp(ScoreOp, SupportedModuleOp, abc.ABC):
    """
    A `torch.nn` loss module of `(input, target) -> loss`.
    """


class SameShapeLossOp(_LossOp):
    """
    `(input: float tensor, target: float tensor) -> loss`, same shapes.

    E.g. `nn.MSELoss`, `nn.L1Loss`, `nn.BCEWithLogitsLoss`.
    """

    SUPPORTS = SAME_SHAPE_LOSSES


class ClassLossOp(_LossOp):
    """
    `(input: float [B, C, *d], target: int [B, *d]) -> loss`.

    E.g. `nn.CrossEntropyLoss` (class ids only), `nn.NLLLoss`, `nn.MultiMarginLoss`.
    """

    SUPPORTS = CLASS_LOSSES
