# Copyright (c) AIoWay Authors - All Rights Reserved

"Typed `Faten` classes of neural network core aten ops."

import dataclasses as dcls

import torch
from torch import ops

from aioway.t.faten.faten import Faten

from ._bases import AdaptivePool, Pad, Softmax

__all__ = [
    "FatenConvolutionDefault",
    "FatenConvolutionBackwardDefault",
    "FatenCol2imDefault",
    "FatenAvgPool1dDefault",
    "FatenAdaptiveAvgPool1dDefault",
    "FatenAdaptiveAvgPool2dDefault",
    "FatenAdaptiveAvgPool2dBackwardDefault",
    "FatenAdaptiveAvgPool3dDefault",
    "FatenAvgPool2dDefault",
    "FatenAvgPool2dBackwardDefault",
    "FatenAvgPool3dDefault",
    "FatenMaxPool2dWithIndicesDefault",
    "FatenMaxPool2dWithIndicesBackwardDefault",
    "FatenMaxPool3dWithIndicesDefault",
    "FatenReflectionPad1dDefault",
    "FatenReflectionPad2dDefault",
    "FatenReflectionPad3dDefault",
    "FatenReplicationPad2dDefault",
    "FatenReplicationPad3dDefault",
    "FatenGridSampler2dDefault",
    "FatenUpsampleBilinear2dVec",
    "FatenUpsampleNearest2dVec",
    "FatenNativeGroupNormDefault",
    "FatenNativeGroupNormBackwardDefault",
    "FatenNativeLayerNormDefault",
    "FatenNativeLayerNormBackwardDefault",
    "FatenNativeBatchNormLegitDefault",
    "FatenNativeBatchNormLegitNoTrainingDefault",
    "FatenNativeBatchNormLegitNoStats",
    "FatenLogSoftmaxDefault",
    "FatenSoftmaxDefault",
    "FatenEmbeddingDefault",
    "FatenEmbeddingDenseBackwardDefault",
    "FatenEmbeddingBagDefault",
]


# Convolution ====


class FatenConvolutionDefault(Faten):
    """
    aten::convolution(
        Tensor input,
        Tensor weight,
        Tensor? bias,
        SymInt[] stride,
        SymInt[] padding,
        SymInt[] dilation,
        bool transposed,
        SymInt[] output_padding,
        SymInt groups,
    ) -> Tensor
    """

    OP = ops.aten.convolution.default

    input: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    stride: list[int]
    padding: list[int]
    dilation: list[int]
    transposed: bool
    output_padding: list[int]
    groups: int


class FatenConvolutionBackwardDefault(Faten):
    """
    aten::convolution_backward(
        Tensor grad_output,
        Tensor input,
        Tensor weight,
        SymInt[]? bias_sizes,
        SymInt[] stride,
        SymInt[] padding,
        SymInt[] dilation,
        bool transposed,
        SymInt[] output_padding,
        SymInt groups,
        bool[3] output_mask,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten.convolution_backward.default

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


class FatenCol2imDefault(Faten):
    """
    aten::col2im(
        Tensor self,
        SymInt[2] output_size,
        int[2] kernel_size,
        int[2] dilation,
        int[2] padding,
        int[2] stride,
    ) -> Tensor
    """

    OP = ops.aten.col2im.default

    self: torch.Tensor
    output_size: list[int]
    kernel_size: list[int]
    dilation: list[int]
    padding: list[int]
    stride: list[int]


# Pooling ====


class FatenAvgPool1dDefault(Faten):
    """
    aten::avg_pool1d(
        Tensor self,
        int[1] kernel_size,
        int[1] stride=[],
        int[1] padding=0,
        bool ceil_mode=False,
        bool count_include_pad=True,
    ) -> Tensor
    """

    OP = ops.aten.avg_pool1d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0] * 1)
    ceil_mode: bool = False
    count_include_pad: bool = True


class FatenAdaptiveAvgPool1dDefault(AdaptivePool):
    """
    aten::adaptive_avg_pool1d(Tensor self, int[1] output_size) -> Tensor
    """

    OP = ops.aten.adaptive_avg_pool1d.default


class FatenAdaptiveAvgPool2dDefault(AdaptivePool):
    """
    aten::_adaptive_avg_pool2d(Tensor self, SymInt[2] output_size) -> Tensor
    """

    OP = ops.aten._adaptive_avg_pool2d.default


class FatenAdaptiveAvgPool2dBackwardDefault(Faten):
    """
    aten::_adaptive_avg_pool2d_backward(Tensor grad_output, Tensor self) -> Tensor
    """

    OP = ops.aten._adaptive_avg_pool2d_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor


class FatenAdaptiveAvgPool3dDefault(AdaptivePool):
    """
    aten::_adaptive_avg_pool3d(Tensor self, SymInt[3] output_size) -> Tensor
    """

    OP = ops.aten._adaptive_avg_pool3d.default


class FatenAvgPool2dDefault(Faten):
    """
    aten::avg_pool2d(
        Tensor self,
        int[2] kernel_size,
        int[2] stride=[],
        int[2] padding=0,
        bool ceil_mode=False,
        bool count_include_pad=True,
        int? divisor_override=None,
    ) -> Tensor
    """

    OP = ops.aten.avg_pool2d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0] * 2)
    ceil_mode: bool = False
    count_include_pad: bool = True
    divisor_override: int | None = None


class FatenAvgPool2dBackwardDefault(Faten):
    """
    aten::avg_pool2d_backward(
        Tensor grad_output,
        Tensor self,
        int[2] kernel_size,
        int[2] stride,
        int[2] padding,
        bool ceil_mode,
        bool count_include_pad,
        int? divisor_override,
    ) -> Tensor
    """

    OP = ops.aten.avg_pool2d_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int]
    padding: list[int]
    ceil_mode: bool
    count_include_pad: bool
    divisor_override: int | None


class FatenAvgPool3dDefault(Faten):
    """
    aten::avg_pool3d(
        Tensor self,
        int[3] kernel_size,
        int[3] stride=[],
        int[3] padding=0,
        bool ceil_mode=False,
        bool count_include_pad=True,
        int? divisor_override=None,
    ) -> Tensor
    """

    OP = ops.aten.avg_pool3d.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0] * 3)
    ceil_mode: bool = False
    count_include_pad: bool = True
    divisor_override: int | None = None


class FatenMaxPool2dWithIndicesDefault(Faten):
    """
    aten::max_pool2d_with_indices(
        Tensor self,
        int[2] kernel_size,
        int[2] stride=[],
        int[2] padding=0,
        int[2] dilation=1,
        bool ceil_mode=False,
    ) -> (Tensor, Tensor)
    """

    OP = ops.aten.max_pool2d_with_indices.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0] * 2)
    dilation: list[int] = dcls.field(default_factory=lambda: [1] * 2)
    ceil_mode: bool = False


class FatenMaxPool2dWithIndicesBackwardDefault(Faten):
    """
    aten::max_pool2d_with_indices_backward(
        Tensor grad_output,
        Tensor self,
        int[2] kernel_size,
        int[2] stride,
        int[2] padding,
        int[2] dilation,
        bool ceil_mode,
        Tensor indices,
    ) -> Tensor
    """

    OP = ops.aten.max_pool2d_with_indices_backward.default

    grad_output: torch.Tensor
    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int]
    padding: list[int]
    dilation: list[int]
    ceil_mode: bool
    indices: torch.Tensor


class FatenMaxPool3dWithIndicesDefault(Faten):
    """
    aten::max_pool3d_with_indices(
        Tensor self,
        int[3] kernel_size,
        int[3] stride=[],
        int[3] padding=0,
        int[3] dilation=1,
        bool ceil_mode=False,
    ) -> (Tensor, Tensor)
    """

    OP = ops.aten.max_pool3d_with_indices.default

    self: torch.Tensor
    kernel_size: list[int]
    stride: list[int] = dcls.field(default_factory=list)
    padding: list[int] = dcls.field(default_factory=lambda: [0] * 3)
    dilation: list[int] = dcls.field(default_factory=lambda: [1] * 3)
    ceil_mode: bool = False


# Padding ====


class FatenReflectionPad1dDefault(Pad):
    """
    aten::reflection_pad1d(Tensor self, SymInt[2] padding) -> Tensor
    """

    OP = ops.aten.reflection_pad1d.default


class FatenReflectionPad2dDefault(Pad):
    """
    aten::reflection_pad2d(Tensor self, SymInt[4] padding) -> Tensor
    """

    OP = ops.aten.reflection_pad2d.default


class FatenReflectionPad3dDefault(Pad):
    """
    aten::reflection_pad3d(Tensor self, SymInt[6] padding) -> Tensor
    """

    OP = ops.aten.reflection_pad3d.default


class FatenReplicationPad2dDefault(Pad):
    """
    aten::replication_pad2d(Tensor self, SymInt[4] padding) -> Tensor
    """

    OP = ops.aten.replication_pad2d.default


class FatenReplicationPad3dDefault(Pad):
    """
    aten::replication_pad3d(Tensor self, SymInt[6] padding) -> Tensor
    """

    OP = ops.aten.replication_pad3d.default


# Resampling ====


class FatenGridSampler2dDefault(Faten):
    """
    aten::grid_sampler_2d(
        Tensor input,
        Tensor grid,
        int interpolation_mode,
        int padding_mode,
        bool align_corners,
    ) -> Tensor
    """

    OP = ops.aten.grid_sampler_2d.default

    input: torch.Tensor
    grid: torch.Tensor
    interpolation_mode: int
    padding_mode: int
    align_corners: bool


class FatenUpsampleBilinear2dVec(Faten):
    """
    aten::upsample_bilinear2d.vec(
        Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors
    ) -> Tensor
    """

    OP = ops.aten.upsample_bilinear2d.vec

    input: torch.Tensor
    output_size: list[int] | None
    align_corners: bool
    scale_factors: list[float] | None


class FatenUpsampleNearest2dVec(Faten):
    """
    aten::upsample_nearest2d.vec(
        Tensor input, SymInt[]? output_size, float[]? scale_factors
    ) -> Tensor
    """

    OP = ops.aten.upsample_nearest2d.vec

    input: torch.Tensor
    output_size: list[int] | None
    scale_factors: list[float] | None


# Normalization ====


class FatenNativeGroupNormDefault(Faten):
    """
    aten::native_group_norm(
        Tensor input,
        Tensor? weight,
        Tensor? bias,
        SymInt N,
        SymInt C,
        SymInt HxW,
        int group,
        float eps,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten.native_group_norm.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    N: int
    C: int
    HxW: int
    group: int
    eps: float


class FatenNativeGroupNormBackwardDefault(Faten):
    """
    aten::native_group_norm_backward(
        Tensor grad_out,
        Tensor input,
        Tensor mean,
        Tensor rstd,
        Tensor? weight,
        SymInt N,
        SymInt C,
        SymInt HxW,
        int group,
        bool[3] output_mask,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten.native_group_norm_backward.default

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


class FatenNativeLayerNormDefault(Faten):
    """
    aten::native_layer_norm(
        Tensor input, SymInt[] normalized_shape, Tensor? weight, Tensor? bias, float eps
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten.native_layer_norm.default

    input: torch.Tensor
    normalized_shape: list[int]
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    eps: float


class FatenNativeLayerNormBackwardDefault(Faten):
    """
    aten::native_layer_norm_backward(
        Tensor grad_out,
        Tensor input,
        SymInt[] normalized_shape,
        Tensor mean,
        Tensor rstd,
        Tensor? weight,
        Tensor? bias,
        bool[3] output_mask,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten.native_layer_norm_backward.default

    grad_out: torch.Tensor
    input: torch.Tensor
    normalized_shape: list[int]
    mean: torch.Tensor
    rstd: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    output_mask: list[bool]


class FatenNativeBatchNormLegitDefault(Faten):
    """
    aten::_native_batch_norm_legit(
        Tensor input,
        Tensor? weight,
        Tensor? bias,
        Tensor(a!) running_mean,
        Tensor(b!) running_var,
        bool training,
        float momentum,
        float eps,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten._native_batch_norm_legit.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    running_mean: torch.Tensor
    running_var: torch.Tensor
    training: bool
    momentum: float
    eps: float


class FatenNativeBatchNormLegitNoTrainingDefault(Faten):
    """
    aten::_native_batch_norm_legit_no_training(
        Tensor input,
        Tensor? weight,
        Tensor? bias,
        Tensor running_mean,
        Tensor running_var,
        float momentum,
        float eps,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten._native_batch_norm_legit_no_training.default

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    running_mean: torch.Tensor
    running_var: torch.Tensor
    momentum: float
    eps: float


class FatenNativeBatchNormLegitNoStats(Faten):
    """
    aten::_native_batch_norm_legit.no_stats(
        Tensor input,
        Tensor? weight,
        Tensor? bias,
        bool training,
        float momentum,
        float eps,
    ) -> (Tensor, Tensor, Tensor)
    """

    OP = ops.aten._native_batch_norm_legit.no_stats

    input: torch.Tensor
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    training: bool
    momentum: float
    eps: float


# Softmax ====


class FatenLogSoftmaxDefault(Softmax):
    """
    aten::_log_softmax(Tensor self, int dim, bool half_to_float) -> Tensor
    """

    OP = ops.aten._log_softmax.default


class FatenSoftmaxDefault(Softmax):
    """
    aten::_softmax(Tensor self, int dim, bool half_to_float) -> Tensor
    """

    OP = ops.aten._softmax.default


# Embedding ====


class FatenEmbeddingDefault(Faten):
    """
    aten::embedding(
        Tensor weight,
        Tensor indices,
        SymInt padding_idx=-1,
        bool scale_grad_by_freq=False,
        bool sparse=False,
    ) -> Tensor
    """

    OP = ops.aten.embedding.default

    weight: torch.Tensor
    indices: torch.Tensor
    padding_idx: int = -1
    scale_grad_by_freq: bool = False
    sparse: bool = False


class FatenEmbeddingDenseBackwardDefault(Faten):
    """
    aten::embedding_dense_backward(
        Tensor grad_output,
        Tensor indices,
        SymInt num_weights,
        SymInt padding_idx,
        bool scale_grad_by_freq,
    ) -> Tensor
    """

    OP = ops.aten.embedding_dense_backward.default

    grad_output: torch.Tensor
    indices: torch.Tensor
    num_weights: int
    padding_idx: int
    scale_grad_by_freq: bool


class FatenEmbeddingBagDefault(Faten):
    """
    aten::_embedding_bag(
        Tensor weight,
        Tensor indices,
        Tensor offsets,
        bool scale_grad_by_freq=False,
        int mode=0,
        bool sparse=False,
        Tensor? per_sample_weights=None,
        bool include_last_offset=False,
        int padding_idx=-1,
    ) -> (Tensor, Tensor, Tensor, Tensor)
    """

    OP = ops.aten._embedding_bag.default

    weight: torch.Tensor
    indices: torch.Tensor
    offsets: torch.Tensor
    scale_grad_by_freq: bool = False
    mode: int = 0
    sparse: bool = False
    per_sample_weights: torch.Tensor | None = None
    include_last_offset: bool = False
    padding_idx: int = -1
