# Copyright (c) AIoWay Authors - All Rights Reserved

"Every core aten op runs through `FATEN_CALL` in fake mode."

from collections import abc as cabc

import pytest
import torch
from torch import _ops

from aioway.t import fake_mode, op_to_faten
from aioway.t.faten.calls import FATEN_CALL

aten = torch.ops.aten


_CPU = {"dtype": torch.float32, "device": torch.device("cpu"), "pin_memory": False}


def _t(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype)


def _i(*shape: int) -> torch.Tensor:
    return _t(*shape, dtype=torch.int64)


def _b(*shape: int) -> torch.Tensor:
    return _t(*shape, dtype=torch.bool)


def _cases() -> cabc.Generator[tuple[_ops.OpOverload, tuple, dict]]:
    "One `(op, args, kwargs)` per core aten op, see `fake_cases`."

    yield aten._adaptive_avg_pool2d.default, (_t(8, 1, 8), [1, 5]), {}
    yield aten._adaptive_avg_pool2d_backward.default, (_t(8, 1, 5), _t(8, 1, 8)), {}
    yield aten._adaptive_avg_pool3d.default, (_t(1, 8, 4, 3, 7), [4, 3, 7]), {}
    yield aten._cdist_forward.default, (_t(3, 5), _t(3, 5), 1.0, 1), {}
    yield _embedding_bag()
    yield aten._fft_c2r.default, (_t(31, dtype=torch.complex64), [0], 0, 60), {}
    yield aten._fft_r2c.default, (_t(1, 4, 7), [2], 0, True), {}
    yield aten._local_scalar_dense.default, (_t(),), {}
    yield aten._log_softmax.default, (_t(4), 0, False), {}
    yield _native_batch_norm_legit()
    yield _native_batch_norm_legit_no_stats()
    yield _native_batch_norm_legit_no_training()
    yield aten._pdist_forward.default, (_t(1, 1),), {}
    yield aten._softmax.default, (_t(5), 0, False), {}
    yield aten._to_copy.default, (_t(dtype=torch.complex64),), {"dtype": torch.float32}
    yield aten.abs.default, (_t(),), {}
    yield aten.acos.default, (_t(),), {}
    yield aten.acosh.default, (_t(),), {}
    yield aten.adaptive_avg_pool1d.default, (_t(1, 2, 8), [4]), {}
    yield aten.add.Scalar, (_t(), 1), {}
    yield aten.add.Tensor, (_t(), 0), {}
    yield aten.addmm.default, (_t(1), _t(2, 2), _t(2, 3)), {"beta": 0.2, "alpha": 0.6}
    yield aten.alias.default, (_t(),), {}
    yield aten.amax.default, (_t(), [0]), {}
    yield aten.amin.default, (_t(), [0]), {}
    yield aten.any.default, (_t(),), {}
    yield aten.any.dim, (_b(1), -1, True), {}
    yield aten.any.dims, (_b(),), {}
    yield aten.arange.start_step, (-1, 2, 2), _CPU
    yield aten.argmax.default, (_t(),), {}
    yield aten.argmin.default, (_t(),), {}
    yield aten.as_strided.default, (_t(1, 110), [1, 51, 10], [110, 2, 1]), {}
    yield aten.asin.default, (_t(20, 20),), {}
    yield aten.asinh.default, (_t(20, 20),), {}
    yield aten.atan.default, (_t(20, 20),), {}
    yield aten.atan2.default, (_t(), _t()), {}
    yield aten.atan2.out, (_t(3), _t(3)), {"out": _t(3)}
    yield aten.atanh.default, (_t(20, 20),), {}
    yield aten.avg_pool1d.default, (_t(1, 2, 8), [2]), {}
    yield _avg_pool2d()
    yield _avg_pool2d_backward()
    yield _avg_pool3d()
    yield aten.bitwise_and.Scalar, (_i(4), 3), {}
    yield aten.bitwise_and.Tensor, (_i(), _i()), {}
    yield aten.bitwise_not.default, (_i(),), {}
    yield aten.bitwise_or.Scalar, (_i(4), 3), {}
    yield aten.bitwise_or.Tensor, (_i(), _i()), {}
    yield aten.bitwise_xor.Scalar, (_i(4), 3), {}
    yield aten.bitwise_xor.Tensor, (_i(), _i()), {}
    yield aten.bmm.default, (_t(5, 5, 5), _t(5, 5, 10)), {}
    yield aten.cat.default, ([_t(2, 5), _t(2, 5), _t(2, 5)], 1), {}
    yield aten.ceil.default, (_t(20, 20),), {}
    yield aten.clamp.Tensor, (_t(), None, _t()), {}
    yield aten.clamp.default, (_i(1, 1, 1), 0, 0), {}
    yield aten.clone.default, (_t(1, 2, 4),), {"memory_format": torch.contiguous_format}
    yield _col2im()
    yield aten.constant_pad_nd.default, (_t(1, 1, 6, 3), [0, 0, 1, 0], 0.0), {}
    yield _convolution()
    yield _convolution_backward()
    yield aten.copy.default, (_t(1), _t(dtype=torch.float64)), {}
    yield aten.cos.default, (_t(),), {}
    yield aten.cosh.default, (_t(),), {}
    yield aten.cumsum.default, (_t(), 0), {}
    yield aten.diagonal.default, (_t(2, 2),), {}
    yield aten.div.Scalar, (_t(), 2), {}
    yield aten.div.Scalar_mode, (_t(4), 2.0), {"rounding_mode": "floor"}
    yield aten.div.Tensor, (_t(5, 1), _t(1, 5)), {}
    yield aten.div.Tensor_mode, (_t(), _t()), {"rounding_mode": "trunc"}
    yield aten.elu.default, (_t(), 1.0), {}
    yield aten.embedding.default, (_t(10, 5), _i()), {}
    yield aten.embedding_dense_backward.default, (_t(5), _i(), 10, -1, False), {}
    yield aten.empty.memory_format, ([1],), {**_CPU, "layout": torch.strided}
    yield aten.empty_strided.default, ([], []), _CPU
    yield aten.eq.Scalar, (_t(), 0), {}
    yield aten.eq.Tensor, (_t(), _t()), {}
    yield aten.erf.default, (_t(20),), {}
    yield aten.exp.default, (_t(),), {}
    yield aten.expand.default, (_t(), [20, 20]), {}
    yield aten.expm1.default, (_t(),), {}
    yield aten.fill.Scalar, (_t(1), 1), {}
    yield aten.flip.default, (_t(5, 5, 5), [0]), {}
    yield aten.floor.default, (_t(20, 20),), {}
    yield aten.fmod.Scalar, (_i(5), 5), {}
    yield aten.fmod.Tensor, (_t(), _t()), {}
    yield aten.full.default, ([1, 0], 0), {**_CPU, "layout": torch.strided}
    yield _full_like()
    yield aten.gather.default, (_t(1), -1, _i(1)), {}
    yield aten.ge.Scalar, (_t(), 0), {}
    yield aten.ge.Tensor, (_t(), _t()), {}
    yield aten.gelu.default, (_t(10, 10),), {}
    yield _grid_sampler_2d()
    yield aten.gt.Scalar, (_t(2, 2), -1), {}
    yield aten.gt.Tensor, (_t(), _t()), {}
    yield aten.hardtanh.default, (_t(20), -1.0, 1.0), {}
    yield aten.index.Tensor, (_t(1), [_i(1, 1)]), {}
    yield aten.index_put.default, (_t(1), [_i(1, 1)], _t(1, 1), True), {}
    yield aten.index_select.default, (_t(5, 3), 1, _i(3)), {}
    yield aten.isinf.default, (_t(5, 5),), {}
    yield aten.isnan.default, (_t(),), {}
    yield aten.le.Scalar, (_i(), 0), {}
    yield aten.le.Tensor, (_i(1, 1), _i(1, 1)), {}
    yield aten.leaky_relu.default, (_t(10, 10),), {}
    yield aten.log.default, (_t(),), {}
    yield aten.log10.default, (_t(),), {}
    yield aten.log1p.default, (_t(),), {}
    yield aten.log2.default, (_t(),), {}
    yield aten.logical_and.default, (_b(5, 10, 5), _b(5, 10, 5)), {}
    yield aten.logical_not.default, (_b(),), {}
    yield aten.logical_or.default, (_b(5, 10), _b(5, 10)), {}
    yield aten.logical_xor.default, (_t(), _t()), {}
    yield aten.lt.Scalar, (_t(2, 2), 1), {}
    yield aten.lt.Tensor, (_t(), _t()), {}
    yield aten.masked_scatter.default, (_t(5, 5), _b(), _t(5, 5)), {}
    yield aten.max.dim, (_t(), 0), {}
    yield _max_pool2d_with_indices()
    yield _max_pool2d_with_indices_backward()
    yield _max_pool3d_with_indices()
    yield aten.maximum.default, (_t(), _t()), {}
    yield aten.mean.default, (_t(5),), {}
    yield aten.mean.dim, (_t(5), [0], True), {}
    yield aten.min.dim, (_t(), 0), {}
    yield aten.minimum.default, (_t(), _t()), {}
    yield aten.mm.default, (_t(2, 2), _t(2, 3)), {}
    yield aten.mul.Scalar, (_t(2, 2), 0.6), {}
    yield aten.mul.Tensor, (_t(), _t()), {}
    yield aten.native_dropout.default, (_t(4, 4), 0.5, True), {}
    yield _native_group_norm()
    yield _native_group_norm_backward()
    yield aten.native_layer_norm.default, (_t(1, 2, 3), [1, 2, 3], None, None, 0.5), {}
    yield _native_layer_norm_backward()
    yield aten.ne.Scalar, (_t(), 0), {}
    yield aten.ne.Tensor, (_i(1), _i(1, 1)), {}
    yield aten.neg.default, (_t(),), {}
    yield aten.nonzero.default, (_t(),), {}
    yield aten.permute.default, (_t(2, 2), [1, 0]), {}
    yield aten.pow.Scalar, (10, _t(3)), {}
    yield aten.pow.Tensor_Scalar, (_t(2, 1, 1, 5), 1.0), {}
    yield aten.pow.Tensor_Tensor, (_t(), _t()), {}
    yield aten.prod.default, (_t(5, 5, 5),), {}
    yield aten.prod.dim_int, (_t(5, 5, 5), 0), {}
    yield aten.rand.default, ([1, 3, 2],), _CPU
    yield aten.randn.default, ([3, 2],), _CPU
    yield aten.randperm.default, (5,), {"dtype": torch.int64, "device": "cpu"}
    yield aten.reciprocal.default, (_t(),), {}
    yield aten.reflection_pad1d.default, (_t(1, 3), [1, 2]), {}
    yield aten.reflection_pad2d.default, (_t(1, 1, 4, 4), [1, 1, 1, 1]), {}
    yield aten.reflection_pad3d.default, (_t(1, 1, 4, 4, 4), [1, 1, 1, 1, 1, 1]), {}
    yield aten.relu.default, (_t(),), {}
    yield aten.remainder.Scalar, (_i(3), 3), {}
    yield aten.remainder.Tensor, (_t(), _t()), {}
    yield aten.repeat.default, (_t(5), [5]), {}
    yield aten.replication_pad2d.default, (_t(6, 2, 4, 4), [0, 0, 2, -4]), {}
    yield aten.replication_pad3d.default, (_t(1, 1, 4, 4, 4), [1, 1, 1, 1, 1, 1]), {}
    yield aten.resize_.default, (_t(), []), {}
    yield aten.round.default, (_t(20, 20),), {}
    yield aten.rsqrt.default, (_t(),), {}
    yield aten.scalar_tensor.default, (0.0,), {**_CPU, "layout": torch.strided}
    yield aten.scatter.src, (_t(5, 5, 5), -1, _i(5, 5, 1), _t(5, 5, 1)), {}
    yield aten.scatter.value, (_t(4), 0, _i(1), -1.0), {}
    yield aten.scatter_add.default, (_t(), 0, _i(), _t()), {}
    yield _scatter_reduce_two()
    yield aten.select.int, (_t(2), 0, 1), {}
    yield aten.select_scatter.default, (_t(5, 5, 5), _t(5, 5), 1, 2), {}
    yield aten.sigmoid.default, (_t(),), {}
    yield aten.sign.default, (_t(20),), {}
    yield aten.sin.default, (_t(),), {}
    yield aten.sinh.default, (_t(),), {}
    yield aten.slice.Tensor, (_t(1, 15), 1, 0, 5), {}
    yield aten.slice_scatter.default, (_t(4), _t(3), 0, 1, 4), {}
    yield aten.sort.default, (_t(1),), {}
    yield aten.split_with_sizes.default, (_t(5, 5, 5), [3, 2]), {}
    yield aten.sqrt.default, (_t(),), {}
    yield aten.squeeze.dim, (_t(1, 1), -1), {}
    yield aten.squeeze.dims, (_t(1, 1), [0, 1]), {}
    yield aten.sub.Scalar, (_t(), 1), {}
    yield aten.sub.Tensor, (_t(), _t()), {}
    yield aten.sum.dim_IntList, (_t(), []), {}
    yield aten.sym_is_contiguous.default, (_t(2, 3),), {}
    yield aten.sym_numel.default, (_t(2, 3),), {}
    yield aten.sym_size.int, (_t(2, 3), 0), {}
    yield aten.sym_storage_offset.default, (_t(2, 3),), {}
    yield aten.sym_stride.int, (_t(2, 3), 0), {}
    yield aten.tan.default, (_t(20, 20),), {}
    yield aten.tanh.default, (_t(),), {}
    yield aten.topk.default, (_t(5, 10, 5), 3), {}
    yield aten.trunc.default, (_t(20, 20),), {}
    yield aten.unsqueeze.default, (_t(5, 10), 0), {}
    yield aten.upsample_bilinear2d.vec, (_t(1, 1, 4, 4), None, False, [2.0, 2.0]), {}
    yield aten.upsample_nearest2d.vec, (_t(1, 1, 4, 4), None, [2.0, 2.0]), {}
    yield aten.var.correction, (_t(5), [0]), {"correction": 1.0, "keepdim": True}
    yield aten.var.dim, (_t(3, 4), [1]), {}
    yield aten.view.default, (_t(1, 1), [1]), {}
    yield aten.where.self, (_b(), _t(), _t()), {}


def _embedding_bag():
    args = (_t(10, 5), _i(5), _i(2), False, 0, False, _t(5))
    return aten._embedding_bag.default, args, {}


def _native_batch_norm_legit():
    args = (_t(3, 1), _t(1), _t(1), _t(1), _t(1), True, 0.0, 1e-05)
    return aten._native_batch_norm_legit.default, args, {}


def _native_batch_norm_legit_no_stats():
    args = (_t(2, 3, 4), _t(3), _t(3), True, 0.1, 1e-05)
    return aten._native_batch_norm_legit.no_stats, args, {}


def _native_batch_norm_legit_no_training():
    args = (_t(3, 2, 4), _t(2), _t(2), _t(2), _t(2), -1.2, 1e-05)
    return aten._native_batch_norm_legit_no_training.default, args, {}


def _avg_pool2d():
    args = (_t(1, 3, 1, 9), [1, 3], [1, 1], [0, 1], True, False)
    return aten.avg_pool2d.default, args, {}


def _avg_pool2d_backward():
    grad, x = _t(1, 3, 1, 4), _t(1, 3, 1, 9)
    args = (grad, x, [1, 6], [1, 3], [0, 2], True, True, None)
    return aten.avg_pool2d_backward.default, args, {}


def _avg_pool3d():
    args = (_t(1, 2, 4, 4, 4), [2, 2, 2], [1, 1, 1], [1, 1, 1], True, False, 2)
    return aten.avg_pool3d.default, args, {}


def _col2im():
    args = (_t(1, 4, 16), [5, 5], [2, 2], [1, 1], [0, 0], [1, 1])
    return aten.col2im.default, args, {}


def _convolution():
    args = (_t(1, 2, 4), _t(2, 2, 4), _t(4), [3], [1], [4], True, [2], 2)
    return aten.convolution.default, args, {}


def _convolution_backward():
    grad, x, w = _t(1, 3, 6), _t(1, 3, 4), _t(3, 3, 3)
    args = (grad, x, w, [3], [2], [2], [1], True, [1], 1, [True, True, True])
    return aten.convolution_backward.default, args, {}


def _full_like():
    kwargs = {"pin_memory": False, "memory_format": torch.preserve_format}
    return aten.full_like.default, (_t(), 1), kwargs


def _grid_sampler_2d():
    args = (_t(2, 3, 5, 5), _t(2, 5, 5, 2), 0, 0, False)
    return aten.grid_sampler_2d.default, args, {}


def _max_pool2d_with_indices():
    args = (_t(1, 2, 1, 3), [1, 3], [1, 2], [0, 0], [1, 1], True)
    return aten.max_pool2d_with_indices.default, args, {}


def _max_pool2d_with_indices_backward():
    grad, x, indices = _t(1, 2, 1, 1), _t(1, 2, 1, 3), _i(1, 2, 1, 1)
    args = (grad, x, [1, 3], [1, 2], [0, 0], [1, 1], True, indices)
    return aten.max_pool2d_with_indices_backward.default, args, {}


def _max_pool3d_with_indices():
    args = (_t(1, 2, 3, 6, 5), [3, 3, 3], [2, 2, 2], [0, 0, 0], [1, 1, 1], True)
    return aten.max_pool3d_with_indices.default, args, {}


def _native_group_norm():
    args = (_t(1, 6, 3), _t(6), _t(6), 1, 6, 3, 2, 0.5)
    return aten.native_group_norm.default, args, {}


def _native_group_norm_backward():
    x, stat = _t(1, 6, 3), _t(1, 2)
    args = (x, x, stat, stat, _t(6), 1, 6, 3, 2, [True, True, True])
    return aten.native_group_norm_backward.default, args, {}


def _native_layer_norm_backward():
    x, stat = _t(1, 2, 3), _t(1, 1, 1)
    args = (x, x, [1, 2, 3], stat, stat, None, None, [True, False, False])
    return aten.native_layer_norm_backward.default, args, {}


def _scatter_reduce_two():
    args = (_t(10, 5), 0, _i(5, 5), _t(5, 5), "sum")
    return aten.scatter_reduce.two, args, {"include_self": False}


@pytest.fixture(scope="module")
def fake_cases() -> dict[_ops.OpOverload, tuple[tuple, dict]]:
    "`_cases()` in fake mode, by op."

    with fake_mode():
        return {op: (args, kwargs) for op, args, kwargs in _cases()}


def test_core_fake_call(core_aten_op: _ops.OpOverload, fake_cases):
    faten = op_to_faten(core_aten_op)
    assert faten is not None

    args, kwargs = fake_cases[core_aten_op]

    with fake_mode():
        FATEN_CALL(faten(*args, **kwargs))
