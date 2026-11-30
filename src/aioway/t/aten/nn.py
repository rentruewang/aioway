# Copyright (c) AIoWay Authors - All Rights Reserved

"Neural network layer ops (forward and backward)."

import abc
import dataclasses as dcls
import typing

import torch
from torch import ops

from aioway.t.sessions import Cost

from .aten import Aten
from .binary import Scalar

__all__ = ["Convolution", "ConvolutionBackward", "Col2im", "AvgPool1d", "AvgPool2d", "AvgPool2dBackward", "AvgPool3d", "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool2dBackward", "AdaptiveAvgPool3d", "MaxPool2dWithIndices", "MaxPool2dWithIndicesBackward", "MaxPool3dWithIndices", "NativeBatchNormLegit", "NativeBatchNormLegitNoStats", "NativeBatchNormLegitNoTraining", "NativeLayerNorm", "NativeLayerNormBackward", "NativeGroupNorm", "NativeGroupNormBackward", "NativeDropout", "Embedding", "EmbeddingDenseBackward", "EmbeddingBag", "ConstantPadNd", "ReflectionPad1d", "ReflectionPad2d", "ReflectionPad3d", "ReplicationPad2d", "ReplicationPad3d", "UpsampleBilinear2dVec", "UpsampleNearest2dVec", "GridSampler2d", "FftR2c", "FftC2r"]


class _NnBase(Aten, abc.ABC):
    "Placeholder `ok` and `cost` for this category."

    @typing.override
    def ok(self) -> bool:
        return True

    @typing.override
    def cost(self) -> Cost:
        return Cost(time=0, memory=0)


class _SelfOutputSize(_NnBase, abc.ABC):
    self: torch.Tensor
    output_size: list[int]


class _SelfPadding(_NnBase, abc.ABC):
    self: torch.Tensor
    padding: list[int]


class Convolution(_NnBase):
    KEY = ops.aten.convolution.default

    input: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    stride: list[int]
    padding: list[int]
    dilation: list[int]
    transposed: bool
    output_padding: list[int]
    groups: int


class ConvolutionBackward(_NnBase):
    KEY = ops.aten.convolution_backward.default

    grad_output: torch.Tensor
    input: torch.Tensor
    weight: torch.Tensor
    bias_sizes: list[int] | None
    stride: list[int]
    padding: list[int]
    dilation: list[int]
    transposed: bool
    output_padding: list[int]
    groups: int
    output_mask: list[bool]


class Col2im(_NnBase):
    KEY = ops.aten.col2im.default

    self: torch.Tensor
    output_size: list[int]
    kernel_size: list[int]
    dilation: list[int]
    padding: list[int]
    stride: list[int]


class AvgPool1d(_NnBase):
    KEY = ops.aten.avg_pool1d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0])
    ceil_mode: bool = False
    count_include_pad: bool = True


class AvgPool2d(_NnBase):
    KEY = ops.aten.avg_pool2d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0, 0])
    ceil_mode: bool = False
    count_include_pad: bool = True
    divisor_override: int | None = None


class AvgPool2dBackward(_NnBase):
    KEY = ops.aten.avg_pool2d_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int]
    padding: list[int]
    ceil_mode: bool
    count_include_pad: bool
    divisor_override: int | None


class AvgPool3d(_NnBase):
    KEY = ops.aten.avg_pool3d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0, 0, 0])
    ceil_mode: bool = False
    count_include_pad: bool = True
    divisor_override: int | None = None


class AdaptiveAvgPool1d(_SelfOutputSize):
    KEY = ops.aten.adaptive_avg_pool1d.default


class AdaptiveAvgPool2d(_SelfOutputSize):
    KEY = ops.aten._adaptive_avg_pool2d.default


class AdaptiveAvgPool2dBackward(_NnBase):
    KEY = ops.aten._adaptive_avg_pool2d_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor


class AdaptiveAvgPool3d(_SelfOutputSize):
    KEY = ops.aten._adaptive_avg_pool3d.default


class MaxPool2dWithIndices(_NnBase):
    KEY = ops.aten.max_pool2d_with_indices.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0, 0])
    dilation: list[int] = dcls.field(default_factory=lambda: [1, 1])
    ceil_mode: bool = False


class MaxPool2dWithIndicesBackward(_NnBase):
    KEY = ops.aten.max_pool2d_with_indices_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int]
    padding: list[int]
    dilation: list[int]
    ceil_mode: bool
    indices: torch.Tensor


class MaxPool3dWithIndices(_NnBase):
    KEY = ops.aten.max_pool3d_with_indices.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0, 0, 0])
    dilation: list[int] = dcls.field(default_factory=lambda: [1, 1, 1])
    ceil_mode: bool = False


class NativeBatchNormLegit(_NnBase):
    KEY = ops.aten._native_batch_norm_legit.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    running_mean: torch.Tensor
    running_var: torch.Tensor
    training: bool
    momentum: float
    eps: float


class NativeBatchNormLegitNoStats(_NnBase):
    KEY = ops.aten._native_batch_norm_legit.no_stats

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    training: bool
    momentum: float
    eps: float


class NativeBatchNormLegitNoTraining(_NnBase):
    KEY = ops.aten._native_batch_norm_legit_no_training.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    running_mean: torch.Tensor
    running_var: torch.Tensor
    momentum: float
    eps: float


class NativeLayerNorm(_NnBase):
    KEY = ops.aten.native_layer_norm.default

    input: torch.Tensor
    normalized_shape: list[int]
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    eps: float


class NativeLayerNormBackward(_NnBase):
    KEY = ops.aten.native_layer_norm_backward.default

    grad_out: torch.Tensor
    input: torch.Tensor
    normalized_shape: list[int]
    mean: torch.Tensor
    rstd: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    output_mask: list[bool]


class NativeGroupNorm(_NnBase):
    KEY = ops.aten.native_group_norm.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    N: int
    C: int
    HxW: int
    group: int
    eps: float


class NativeGroupNormBackward(_NnBase):
    KEY = ops.aten.native_group_norm_backward.default

    grad_out: torch.Tensor
    input: torch.Tensor
    mean: torch.Tensor
    rstd: torch.Tensor
    weight: torch.Tensor | None
    N: int
    C: int
    HxW: int
    group: int
    output_mask: list[bool]


class NativeDropout(_NnBase):
    KEY = ops.aten.native_dropout.default

    input: torch.Tensor
    p: float
    train: bool | None


class Embedding(_NnBase):
    KEY = ops.aten.embedding.default

    weight: torch.Tensor
    indices: torch.Tensor
    padding_idx: int = -1
    scale_grad_by_freq: bool = False
    sparse: bool = False


class EmbeddingDenseBackward(_NnBase):
    KEY = ops.aten.embedding_dense_backward.default

    grad_output: torch.Tensor
    indices: torch.Tensor
    num_weights: int
    padding_idx: int
    scale_grad_by_freq: bool


class EmbeddingBag(_NnBase):
    KEY = ops.aten._embedding_bag.default

    weight: torch.Tensor
    indices: torch.Tensor
    offsets: torch.Tensor
    scale_grad_by_freq: bool = False
    mode: int = 0
    sparse: bool = False
    per_sample_weights: torch.Tensor | None = None
    include_last_offset: bool = False
    padding_idx: int = -1


class ConstantPadNd(_NnBase):
    KEY = ops.aten.constant_pad_nd.default

    self: torch.Tensor
    pad: list[int]
    value: Scalar = 0


class ReflectionPad1d(_SelfPadding):
    KEY = ops.aten.reflection_pad1d.default


class ReflectionPad2d(_SelfPadding):
    KEY = ops.aten.reflection_pad2d.default


class ReflectionPad3d(_SelfPadding):
    KEY = ops.aten.reflection_pad3d.default


class ReplicationPad2d(_SelfPadding):
    KEY = ops.aten.replication_pad2d.default


class ReplicationPad3d(_SelfPadding):
    KEY = ops.aten.replication_pad3d.default


class UpsampleBilinear2dVec(_NnBase):
    KEY = ops.aten.upsample_bilinear2d.vec

    input: torch.Tensor
    output_size: list[int] | None
    align_corners: bool
    scale_factors: list[float] | None


class UpsampleNearest2dVec(_NnBase):
    KEY = ops.aten.upsample_nearest2d.vec

    input: torch.Tensor
    output_size: list[int] | None
    scale_factors: list[float] | None


class GridSampler2d(_NnBase):
    KEY = ops.aten.grid_sampler_2d.default

    input: torch.Tensor
    grid: torch.Tensor
    interpolation_mode: int
    padding_mode: int
    align_corners: bool


class FftR2c(_NnBase):
    KEY = ops.aten._fft_r2c.default

    self: torch.Tensor
    dim: list[int]
    normalization: int
    onesided: bool


class FftC2r(_NnBase):
    KEY = ops.aten._fft_c2r.default

    self: torch.Tensor
    dim: list[int]
    normalization: int
    last_dim_size: int
