# Copyright (c) AIoWay Authors - All Rights Reserved

"`FATEN_FLOPS`, the number of unit operations of each `Faten`, a device independent cost heuristic."

import math

import torch

from aioway._pytrees import find_nested_tensors

from .faten import Faten
from .ir import (
    FatenAbsDefault,
    FatenAcosDefault,
    FatenAcoshDefault,
    FatenAdaptiveAvgPool1dDefault,
    FatenAdaptiveAvgPool2dBackwardDefault,
    FatenAdaptiveAvgPool2dDefault,
    FatenAdaptiveAvgPool3dDefault,
    FatenAddmmDefault,
    FatenAddScalar,
    FatenAddTensor,
    FatenAliasDefault,
    FatenAmaxDefault,
    FatenAminDefault,
    FatenAnyDefault,
    FatenAnyDim,
    FatenAnyDims,
    FatenArangeStartStep,
    FatenArgmaxDefault,
    FatenArgminDefault,
    FatenAsinDefault,
    FatenAsinhDefault,
    FatenAsStridedDefault,
    FatenAtan2Default,
    FatenAtan2Out,
    FatenAtanDefault,
    FatenAtanhDefault,
    FatenAvgPool1dDefault,
    FatenAvgPool2dBackwardDefault,
    FatenAvgPool2dDefault,
    FatenAvgPool3dDefault,
    FatenBitwiseAndScalar,
    FatenBitwiseAndTensor,
    FatenBitwiseNotDefault,
    FatenBitwiseOrScalar,
    FatenBitwiseOrTensor,
    FatenBitwiseXorScalar,
    FatenBitwiseXorTensor,
    FatenBmmDefault,
    FatenCatDefault,
    FatenCdistForwardDefault,
    FatenCeilDefault,
    FatenClampDefault,
    FatenClampTensor,
    FatenCloneDefault,
    FatenCol2imDefault,
    FatenConstantPadNdDefault,
    FatenConvolutionBackwardDefault,
    FatenConvolutionDefault,
    FatenCopyDefault,
    FatenCosDefault,
    FatenCoshDefault,
    FatenCumsumDefault,
    FatenDiagonalDefault,
    FatenDivScalar,
    FatenDivScalarMode,
    FatenDivTensor,
    FatenDivTensorMode,
    FatenEluDefault,
    FatenEmbeddingBagDefault,
    FatenEmbeddingDefault,
    FatenEmbeddingDenseBackwardDefault,
    FatenEmptyMemoryFormat,
    FatenEmptyStridedDefault,
    FatenEqScalar,
    FatenEqTensor,
    FatenErfDefault,
    FatenExpandDefault,
    FatenExpDefault,
    FatenExpm1Default,
    FatenFftC2rDefault,
    FatenFftR2cDefault,
    FatenFillScalar,
    FatenFlipDefault,
    FatenFloorDefault,
    FatenFmodScalar,
    FatenFmodTensor,
    FatenFullDefault,
    FatenFullLikeDefault,
    FatenGatherDefault,
    FatenGeluDefault,
    FatenGeScalar,
    FatenGeTensor,
    FatenGridSampler2dDefault,
    FatenGtScalar,
    FatenGtTensor,
    FatenHardtanhDefault,
    FatenIndexPutDefault,
    FatenIndexSelectDefault,
    FatenIndexTensor,
    FatenIsinfDefault,
    FatenIsnanDefault,
    FatenLeakyReluDefault,
    FatenLeScalar,
    FatenLeTensor,
    FatenLocalScalarDenseDefault,
    FatenLog1pDefault,
    FatenLog2Default,
    FatenLog10Default,
    FatenLogDefault,
    FatenLogicalAndDefault,
    FatenLogicalNotDefault,
    FatenLogicalOrDefault,
    FatenLogicalXorDefault,
    FatenLogSoftmaxDefault,
    FatenLtScalar,
    FatenLtTensor,
    FatenMaskedScatterDefault,
    FatenMaxDim,
    FatenMaximumDefault,
    FatenMaxPool2dWithIndicesBackwardDefault,
    FatenMaxPool2dWithIndicesDefault,
    FatenMaxPool3dWithIndicesDefault,
    FatenMeanDefault,
    FatenMeanDim,
    FatenMinDim,
    FatenMinimumDefault,
    FatenMmDefault,
    FatenMulScalar,
    FatenMulTensor,
    FatenNativeBatchNormLegitDefault,
    FatenNativeBatchNormLegitNoStats,
    FatenNativeBatchNormLegitNoTrainingDefault,
    FatenNativeDropoutDefault,
    FatenNativeGroupNormBackwardDefault,
    FatenNativeGroupNormDefault,
    FatenNativeLayerNormBackwardDefault,
    FatenNativeLayerNormDefault,
    FatenNegDefault,
    FatenNeScalar,
    FatenNeTensor,
    FatenNonzeroDefault,
    FatenPdistForwardDefault,
    FatenPermuteDefault,
    FatenPowScalar,
    FatenPowTensorScalar,
    FatenPowTensorTensor,
    FatenProdDefault,
    FatenProdDimInt,
    FatenRandDefault,
    FatenRandnDefault,
    FatenRandpermDefault,
    FatenReciprocalDefault,
    FatenReflectionPad1dDefault,
    FatenReflectionPad2dDefault,
    FatenReflectionPad3dDefault,
    FatenReluDefault,
    FatenRemainderScalar,
    FatenRemainderTensor,
    FatenRepeatDefault,
    FatenReplicationPad2dDefault,
    FatenReplicationPad3dDefault,
    FatenResizeDefault,
    FatenRoundDefault,
    FatenRsqrtDefault,
    FatenScalarTensorDefault,
    FatenScatterAddDefault,
    FatenScatterReduceTwo,
    FatenScatterSrc,
    FatenScatterValue,
    FatenSelectInt,
    FatenSelectScatterDefault,
    FatenSigmoidDefault,
    FatenSignDefault,
    FatenSinDefault,
    FatenSinhDefault,
    FatenSliceScatterDefault,
    FatenSliceTensor,
    FatenSoftmaxDefault,
    FatenSortDefault,
    FatenSplitWithSizesDefault,
    FatenSqrtDefault,
    FatenSqueezeDim,
    FatenSqueezeDims,
    FatenSubScalar,
    FatenSubTensor,
    FatenSumDimIntList,
    FatenSymIsContiguousDefault,
    FatenSymNumelDefault,
    FatenSymSizeInt,
    FatenSymStorageOffsetDefault,
    FatenSymStrideInt,
    FatenTanDefault,
    FatenTanhDefault,
    FatenToCopyDefault,
    FatenTopkDefault,
    FatenTruncDefault,
    FatenUnsqueezeDefault,
    FatenUpsampleBilinear2dVec,
    FatenUpsampleNearest2dVec,
    FatenVarCorrection,
    FatenVarDim,
    FatenViewDefault,
    FatenWhereSelf,
)
from .ir._bases import Binary
from .muxes import FatenMux

__all__ = ["FATEN_FLOPS"]

FATEN_FLOPS: FatenMux[int] = FatenMux("flops")
"""
Unit operations: 1 per multiply-add, 1 per elementwise op.
Scale per device later.
"""


# Elementwise ====


@FATEN_FLOPS.register(
    FatenAbsDefault,
    FatenAcosDefault,
    FatenAcoshDefault,
    FatenAdaptiveAvgPool1dDefault,
    FatenAdaptiveAvgPool2dBackwardDefault,
    FatenAdaptiveAvgPool2dDefault,
    FatenAdaptiveAvgPool3dDefault,
    FatenAmaxDefault,
    FatenAminDefault,
    FatenAnyDefault,
    FatenAnyDim,
    FatenAnyDims,
    FatenArgmaxDefault,
    FatenArgminDefault,
    FatenAsinDefault,
    FatenAsinhDefault,
    FatenAtan2Default,
    FatenAtan2Out,
    FatenAtanDefault,
    FatenAtanhDefault,
    FatenBitwiseAndScalar,
    FatenBitwiseAndTensor,
    FatenBitwiseNotDefault,
    FatenBitwiseOrScalar,
    FatenBitwiseOrTensor,
    FatenBitwiseXorScalar,
    FatenBitwiseXorTensor,
    FatenCeilDefault,
    FatenClampDefault,
    FatenClampTensor,
    FatenCol2imDefault,
    FatenCosDefault,
    FatenCoshDefault,
    FatenCumsumDefault,
    FatenDivScalarMode,
    FatenDivTensorMode,
    FatenEluDefault,
    FatenEmbeddingDenseBackwardDefault,
    FatenErfDefault,
    FatenExpDefault,
    FatenExpm1Default,
    FatenFloorDefault,
    FatenFmodScalar,
    FatenFmodTensor,
    FatenGeluDefault,
    FatenGridSampler2dDefault,
    FatenHardtanhDefault,
    FatenIndexPutDefault,
    FatenIsinfDefault,
    FatenIsnanDefault,
    FatenLeakyReluDefault,
    FatenLog10Default,
    FatenLog1pDefault,
    FatenLog2Default,
    FatenLogDefault,
    FatenLogSoftmaxDefault,
    FatenLogicalAndDefault,
    FatenLogicalNotDefault,
    FatenLogicalOrDefault,
    FatenLogicalXorDefault,
    FatenMaskedScatterDefault,
    FatenMaxDim,
    FatenMaximumDefault,
    FatenMeanDefault,
    FatenMeanDim,
    FatenMinDim,
    FatenMinimumDefault,
    FatenNativeBatchNormLegitDefault,
    FatenNativeBatchNormLegitNoStats,
    FatenNativeBatchNormLegitNoTrainingDefault,
    FatenNativeDropoutDefault,
    FatenNativeGroupNormBackwardDefault,
    FatenNativeGroupNormDefault,
    FatenNativeLayerNormBackwardDefault,
    FatenNativeLayerNormDefault,
    FatenNegDefault,
    FatenNonzeroDefault,
    FatenPowScalar,
    FatenPowTensorScalar,
    FatenPowTensorTensor,
    FatenProdDefault,
    FatenProdDimInt,
    FatenReciprocalDefault,
    FatenReluDefault,
    FatenRemainderScalar,
    FatenRemainderTensor,
    FatenRoundDefault,
    FatenRsqrtDefault,
    FatenScatterAddDefault,
    FatenScatterReduceTwo,
    FatenScatterSrc,
    FatenScatterValue,
    FatenSigmoidDefault,
    FatenSignDefault,
    FatenSinDefault,
    FatenSinhDefault,
    FatenSoftmaxDefault,
    FatenSortDefault,
    FatenSqrtDefault,
    FatenSumDimIntList,
    FatenTanDefault,
    FatenTanhDefault,
    FatenTopkDefault,
    FatenTruncDefault,
    FatenUpsampleBilinear2dVec,
    FatenUpsampleNearest2dVec,
    FatenVarCorrection,
    FatenVarDim,
    FatenWhereSelf,
)
@FATEN_FLOPS.default
def _elementwise_flops(faten: Faten) -> int:
    # 1 per element of the largest input.
    # Also the non-core ops that pass through decomposition (e.g. `add_`, `copy_`).
    _, args, kwargs = faten.unpack()
    return max((t.numel() for t in find_nested_tensors((args, kwargs))), default=0)


# No compute: views, copies, creation, gather / scatter, metadata ====


@FATEN_FLOPS.register(
    FatenAliasDefault,
    FatenAsStridedDefault,
    FatenCatDefault,
    FatenCloneDefault,
    FatenConstantPadNdDefault,
    FatenCopyDefault,
    FatenDiagonalDefault,
    FatenExpandDefault,
    FatenFlipDefault,
    FatenPermuteDefault,
    FatenRepeatDefault,
    FatenSelectInt,
    FatenSliceTensor,
    FatenSplitWithSizesDefault,
    FatenSqueezeDim,
    FatenSqueezeDims,
    FatenToCopyDefault,
    FatenUnsqueezeDefault,
    FatenViewDefault,
    FatenReflectionPad1dDefault,
    FatenReflectionPad2dDefault,
    FatenReflectionPad3dDefault,
    FatenReplicationPad2dDefault,
    FatenReplicationPad3dDefault,
    FatenArangeStartStep,
    FatenEmptyMemoryFormat,
    FatenEmptyStridedDefault,
    FatenFillScalar,
    FatenFullDefault,
    FatenFullLikeDefault,
    FatenScalarTensorDefault,
    FatenRandDefault,
    FatenRandnDefault,
    FatenRandpermDefault,
    FatenGatherDefault,
    FatenIndexSelectDefault,
    FatenSelectScatterDefault,
    FatenSliceScatterDefault,
    FatenEmbeddingDefault,
    FatenSymIsContiguousDefault,
    FatenSymNumelDefault,
    FatenSymSizeInt,
    FatenSymStorageOffsetDefault,
    FatenSymStrideInt,
    FatenResizeDefault,
    FatenLocalScalarDenseDefault,
)
def _no_flops(faten: Faten) -> int:
    return 0


# Linear algebra ====


@FATEN_FLOPS.register(FatenMmDefault, FatenBmmDefault)
def _matmul_flops(f: FatenMmDefault | FatenBmmDefault) -> int:
    # (b) * m * k * n multiply-adds.
    return f.self.numel() * f.mat2.shape[-1]


@FATEN_FLOPS.register(FatenAddmmDefault)
def _addmm_flops(f: FatenAddmmDefault) -> int:
    # m * k * n multiply-adds, then m * n adds.
    return f.mat1.numel() * f.mat2.shape[-1] + f.mat1.shape[0] * f.mat2.shape[-1]


@FATEN_FLOPS.register(FatenCdistForwardDefault)
def _cdist_flops(f: FatenCdistForwardDefault) -> int:
    # (b) * p * r * m, 3 ops each: sub, pow, add.
    return 3 * f.x1.numel() * f.x2.shape[-2]


@FATEN_FLOPS.register(FatenPdistForwardDefault)
def _pdist_flops(f: FatenPdistForwardDefault) -> int:
    n, m = f.self.shape
    return 3 * n * (n - 1) // 2 * m


# Convolution and pooling ====


@FATEN_FLOPS.register(FatenConvolutionDefault)
def _conv_flops(f: FatenConvolutionDefault) -> int:
    return _conv(f.input, f.weight, f.stride, f.padding, f.dilation, f.transposed)


@FATEN_FLOPS.register(FatenConvolutionBackwardDefault)
def _conv_backward_flops(f: FatenConvolutionBackwardDefault) -> int:
    # Grad of input and of weight, each about a forward.
    return 2 * _conv(f.input, f.weight, f.stride, f.padding, f.dilation, f.transposed)


@FATEN_FLOPS.register(
    FatenAvgPool1dDefault,
    FatenAvgPool2dDefault,
    FatenAvgPool3dDefault,
    FatenMaxPool2dWithIndicesDefault,
    FatenMaxPool3dWithIndicesDefault,
)
def _pool_flops(
    f: (
        FatenAvgPool1dDefault
        | FatenAvgPool2dDefault
        | FatenAvgPool3dDefault
        | FatenMaxPool2dWithIndicesDefault
        | FatenMaxPool3dWithIndicesDefault
    ),
) -> int:
    # 1 op per window element, per output element.
    k = len(f.kernel_size)
    stride = f.stride or f.kernel_size
    out = _out_spatial(f.self.shape[-k:], f.kernel_size, stride, f.padding, [1])
    return math.prod(f.self.shape[:-k]) * math.prod(out) * math.prod(f.kernel_size)


@FATEN_FLOPS.register(
    FatenAvgPool2dBackwardDefault, FatenMaxPool2dWithIndicesBackwardDefault
)
def _pool_backward_flops(
    f: FatenAvgPool2dBackwardDefault | FatenMaxPool2dWithIndicesBackwardDefault,
) -> int:
    return f.grad_output.numel() * math.prod(f.kernel_size)


def _conv(input, weight, stride, padding, dilation, transposed: bool) -> int:
    kernel = weight.shape[2:]

    # Transposed: every input element scatters into a window.
    if transposed:
        return input.numel() * weight.shape[1] * math.prod(kernel)

    out = _out_spatial(input.shape[2:], kernel, stride, padding, dilation)
    per_out = weight.shape[1] * math.prod(kernel)
    return input.shape[0] * weight.shape[0] * math.prod(out) * per_out


def _out_spatial(size, kernel, stride, padding, dilation) -> list[int]:
    k = len(size)
    stride, padding, dilation = (_expand(x, k) for x in (stride, padding, dilation))
    return [
        (s + 2 * p - d * (kk - 1) - 1) // st + 1
        for s, kk, st, p, d in zip(size, kernel, stride, padding, dilation)
    ]


def _expand(x, k: int) -> list[int]:
    return list(x) * k if len(x) == 1 else list(x)


# Binary ====


@FATEN_FLOPS.register(
    FatenAddTensor,
    FatenAddScalar,
    FatenSubTensor,
    FatenSubScalar,
    FatenMulTensor,
    FatenMulScalar,
    FatenDivTensor,
    FatenDivScalar,
    FatenEqTensor,
    FatenEqScalar,
    FatenNeTensor,
    FatenNeScalar,
    FatenGeTensor,
    FatenGeScalar,
    FatenGtTensor,
    FatenGtScalar,
    FatenLeTensor,
    FatenLeScalar,
    FatenLtTensor,
    FatenLtScalar,
)
def _binary_flops(f: Binary) -> int:
    return _broadcast_shape(f.self, f.other).numel()


def _broadcast_shape(lhs, rhs) -> torch.Size:
    match isinstance(lhs, torch.Tensor), isinstance(rhs, torch.Tensor):
        case True, True:
            return torch.broadcast_shapes(lhs.shape, rhs.shape)
        case True, False:
            return lhs.shape
        case False, True:
            return rhs.shape
        case _:
            return torch.Size([])


# Indexing ====


@FATEN_FLOPS.register(FatenIndexTensor)
def _index_flops(f: FatenIndexTensor) -> int:
    # Worst case: every element is selected.
    return f.self.numel()


# Others ====


@FATEN_FLOPS.register(FatenEmbeddingBagDefault)
def _embedding_bag_flops(f: FatenEmbeddingBagDefault) -> int:
    # 1 add per looked up element.
    return f.indices.numel() * f.weight.shape[-1]


@FATEN_FLOPS.register(FatenFftR2cDefault, FatenFftC2rDefault)
def _fft_flops(f: FatenFftR2cDefault | FatenFftC2rDefault) -> int:
    # 5 n log2(m) per transformed dim of size m.
    n = f.self.numel()
    return sum(
        int(5 * n * math.log2(f.self.shape[d])) for d in f.dim if f.self.shape[d] > 1
    )
