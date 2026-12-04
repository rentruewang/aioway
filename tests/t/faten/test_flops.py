# Copyright (c) AIoWay Authors - All Rights Reserved

import loguru as L
import torch

from aioway.t.faten.flops import FATEN_FLOPS, _warn_no_flops
from aioway.t.faten.ir import (
    FatenAdd_Tensor,
    FatenAddmmDefault,
    FatenAddScalar,
    FatenAddTensor,
    FatenBmmDefault,
    FatenConvolutionDefault,
    FatenCopy_Default,
    FatenMmDefault,
    FatenReluDefault,
    FatenUniform_Default,
    FatenViewDefault,
)
from aioway.t.faten.muxes import FatenUnknown


def _t(*shape: int) -> torch.Tensor:
    return torch.empty(shape, device="meta")


def test_mm_flops():
    # m * k * n multiply-adds.
    assert FATEN_FLOPS(FatenMmDefault(_t(2, 3), _t(3, 4))) == 2 * 3 * 4


def test_bmm_flops():
    assert FATEN_FLOPS(FatenBmmDefault(_t(5, 2, 3), _t(5, 3, 4))) == 5 * 2 * 3 * 4


def test_addmm_flops():
    # Matmul, then adding the bias.
    flops = FATEN_FLOPS(FatenAddmmDefault(_t(2, 4), _t(2, 3), _t(3, 4)))
    assert flops == 2 * 3 * 4 + 2 * 4


def test_add_broadcast_flops():
    assert FATEN_FLOPS(FatenAddTensor(_t(2, 1, 4), _t(3, 4))) == 2 * 3 * 4


def test_add_scalar_flops():
    assert FATEN_FLOPS(FatenAddScalar(_t(2, 3), 1)) == 2 * 3


def test_elementwise_flops():
    assert FATEN_FLOPS(FatenReluDefault(_t(2, 3))) == 2 * 3


def test_view_no_flops():
    assert FATEN_FLOPS(FatenViewDefault(_t(2, 3), [6])) == 0


def test_conv_flops():
    # 1 output channel, 2 x 2 output, 3 x 3 kernel over 1 input channel.
    conv = FatenConvolutionDefault(
        _t(1, 1, 4, 4), _t(1, 1, 3, 3), None, [1], [0], [1], False, [0], 1
    )
    assert FATEN_FLOPS(conv) == 2 * 2 * 3 * 3


def test_inplace_flops():
    # Same count as the functional ops.
    add_ = FatenAdd_Tensor(_t(2, 3), _t(3))
    assert FATEN_FLOPS(add_) == FATEN_FLOPS(FatenAddTensor(_t(2, 3), _t(3)))
    assert FATEN_FLOPS(FatenCopy_Default(_t(2, 3), _t(2, 3))) == 0
    assert FATEN_FLOPS(FatenUniform_Default(_t(2, 3))) == 2 * 3


def test_unknown_flops_warns():
    # `randint.low` has no `Faten` class.
    logs: list[str] = []
    sink = L.logger.add(logs.append, level="WARNING")
    _warn_no_flops.cache_clear()

    try:
        FATEN_FLOPS(FatenUnknown(torch.ops.aten.randint.low, (0, 5, [3]), {}))
    finally:
        L.logger.remove(sink)

    assert any("aten.randint.low" in log for log in logs)
