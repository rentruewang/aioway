# Copyright (c) AIoWay Authors - All Rights Reserved

"The adaptors for `nn.*`. Split into 2 types: losses and unary."

import abc
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway.t import PureDomain, float_tensor_domain, int_tensor_domain, tensor_domain

from .ops import ExprOp, Op
from .scores import ScoreOp
from .thunks import ModuleOp

__all__ = ["SupportedModuleOp", "wrap_nn_op"]

_SUPPORT_NN_TO_OP: dict[type[nn.Module], type[SupportedModuleOp]] = {}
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


class SupportedModuleOp(ModuleOp, abc.ABC):
    """
    A `ModuleOp` that only accepts the `nn.Module` types in `SUPPORTS`.

    Subclasses defining `SUPPORTS` are registered for `wrap_nn`.
    """

    SUPPORTS: typing.ClassVar[tuple[type[nn.Module], ...]]
    "The `nn.Module` types this `Op` accepts, checked on instantiation."

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        for nn_type in cls.__dict__.get("SUPPORTS", ()):
            if nn_type in _SUPPORT_NN_TO_OP:
                raise TypeError(
                    f"{nn_type} is already supported by {_SUPPORT_NN_TO_OP[nn_type]}."
                )

            _SUPPORT_NN_TO_OP[nn_type] = cls

    def __post_init__(self) -> None:
        if not isinstance(self.net, self.SUPPORTS):
            raise TypeError(f"{type(self).__name__} does not support {type(self.net)}.")

        super().__post_init__()


def wrap_nn_op(module: nn.Module, /, *inputs: Op) -> SupportedModuleOp:
    """
    Wrap `module` applied to `inputs` in the `Op` that supports it.

    The closest registered base class of `module` is used, e.g. `nn.ZeroPad2d` by `nn.ConstantPad2d`.
    """

    for nn_type in type(module).__mro__:
        if nn_type in _SUPPORT_NN_TO_OP:
            op_type: typing.Any = _SUPPORT_NN_TO_OP[nn_type]
            return op_type(module, *inputs)

    raise TypeError(f"No `Op` supports {type(module)}.")


# Unary ====


class _UnaryModuleOpMixin[M: nn.Module](
    SupportedModuleOp, ExprOp[torch.Tensor], abc.ABC
):
    """
    A `nn.Module` applied to one input: `(input: tensor) -> tensor`.
    """

    module: M
    "The module."

    input: Op[torch.Tensor]
    "The `Op` producing the module's input."

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[PureDomain]:
        return [tensor_domain()]

    @typing.override
    def _infer_domain(self) -> PureDomain:
        domain = self.input.__domain__

        # A super domain (e.g. `ANY`) is narrowed.
        if not isinstance(domain, PureDomain) or not domain.is_sub(tensor_domain()):
            domain = tensor_domain()

        return self._layer_domain(domain)

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.module(self.input())

    @property
    @typing.override
    def net(self) -> M:
        return self.module

    @abc.abstractmethod
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        raise NotImplementedError


class LinearOp(_UnaryModuleOpMixin[nn.Module]):
    """
    A linear layer: `(input: float tensor) -> float tensor`.

    E.g. `nn.Linear`, `nn.GLU`.
    """

    SUPPORTS = LINEARS

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return tensor_domain()


class SameShapeOp(_UnaryModuleOpMixin[nn.Module]):
    """
    A `torch.nn` layer whose output has the input's shape:
    `(input: float tensor) -> float tensor`.

    E.g. `nn.Dropout`, `nn.LayerNorm`, `nn.BatchNorm1d`, `nn.ReLU`.
    """

    SUPPORTS = ACTIVATIONS + DROPOUTS + NORMS + ENCODERS

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return input


class ViewOp(_UnaryModuleOpMixin[nn.Module]):
    """
    A `torch.nn` layer that views the input in another shape, values unchanged:
    `(input: tensor) -> tensor`.

    E.g. `nn.Flatten`, `nn.Unflatten`.
    """

    SUPPORTS = VIEWS

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return tensor_domain()


class EmbeddingOp(_UnaryModuleOpMixin[nn.Embedding]):
    """
    A `nn.Embedding`: `(input: int tensor) -> float tensor`.
    """

    SUPPORTS = EMBEDDINGS

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[PureDomain]:
        return [int_tensor_domain()]

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return float_tensor_domain()


class SoftmaxOp(_UnaryModuleOpMixin[nn.Softmax | nn.Softmin | nn.LogSoftmax]):
    """
    A `nn.Softmax`, `nn.Softmin` or `nn.LogSoftmax`: `(input: float tensor) -> float tensor`,
    where the output (`exp` of it for `nn.LogSoftmax`) sums to 1 along `dim`.
    """

    SUPPORTS = SOFTMAXES

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return tensor_domain()

    @property
    def dim(self) -> int | None:
        "The dimension that sums to 1."
        return self.module.dim


class GridLayerOp(_UnaryModuleOpMixin[nn.Module]):
    """
    A convolution, pooling, padding or upsampling layer:
    `(input: float grid) -> float grid`.

    A grid is N-D: a list (1D), a list of lists (2D), and so on,
    e.g. `nn.Conv2d`, `nn.MaxPool1d`, `nn.ZeroPad2d`, `nn.Upsample`.
    """

    SUPPORTS = CONVS + POOLS + PADS + RESIZES

    @typing.override
    def _layer_domain(self, input: PureDomain) -> PureDomain:
        return tensor_domain()


# Losses ====


class _LossOpMixin[M: nn.Module](ScoreOp, SupportedModuleOp, abc.ABC):
    """
    A `torch.nn` loss module, applied to the input `Op`s.
    """

    module: M
    "The loss module."

    @property
    @typing.override
    def net(self) -> M:
        return self.module


class _BinaryLossOpMixin(_LossOpMixin[nn.Module], abc.ABC):
    """
    A loss of `(input, target) -> loss`.
    """

    input: Op[torch.Tensor]
    "The prediction."

    target: Op[torch.Tensor]
    "The target."

    @typing.override
    def execute(self) -> torch.Tensor:
        return self.module(self.input(), self.target())


class SameShapeLossOp(_BinaryLossOpMixin):
    """
    `(input: float tensor, target: float tensor) -> loss`, same shapes.

    E.g. `nn.MSELoss`, `nn.L1Loss`, `nn.BCEWithLogitsLoss`.
    """

    SUPPORTS = SAME_SHAPE_LOSSES

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[PureDomain]:
        return [float_tensor_domain(), float_tensor_domain()]


class ClassLossOp(_BinaryLossOpMixin):
    """
    `(input: float [B, C, *d], target: int [B, *d]) -> loss`.

    E.g. `nn.CrossEntropyLoss` (class ids only), `nn.NLLLoss`, `nn.MultiMarginLoss`.
    """

    SUPPORTS = CLASS_LOSSES

    @property
    @typing.override
    def __required_domains__(self) -> cabc.Sequence[PureDomain]:
        return [float_tensor_domain(), int_tensor_domain()]
