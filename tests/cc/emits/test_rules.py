# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.cc.emits import (
    ClfLogitHeadEmit,
    ImageRegressorEmit,
    MlpEmit,
    NormEmit,
    emit,
    float_list_tspec,
    float_range_list_tspec,
    int_range_item_tspec,
    layer_norm_emit,
    linear_regression,
)
from aioway.t import (
    AxisOrdering,
    float_range_tspec,
    image_tspec,
    int_tensor_tspec,
    seq,
    tensor_tspec,
)

VEC = float_list_tspec(4)
OUT = float_list_tspec(2)
IMG = float_range_list_tspec(0, 1, 3, 8, 8)
CLS = int_range_item_tspec(0, 9)
CONV = ImageRegressorEmit([5], [3], [1])
CLF = ClfLogitHeadEmit(linear_regression)


@pytest.mark.parametrize(
    "rule, observ, action, ins, outs",
    [
        (linear_regression, VEC, OUT, (7, 4), (7, 2)),
        (MlpEmit([8]), VEC, OUT, (7, 4), (7, 2)),
        (layer_norm_emit, VEC, VEC, (7, 4), (7, 4)),
        (NormEmit("batch"), IMG, IMG, (7, 3, 8, 8), (7, 3, 8, 8)),
        (CONV, IMG, OUT, (7, 3, 8, 8), (7, 2)),
        (CLF, VEC, CLS, (7, 4), (7, 10)),
    ],
)
def test_emits(rule, observ, action, ins, outs):
    assert rule(observ, action)(torch.zeros(ins)).shape == outs


@pytest.mark.parametrize(
    "rule, observ, action",
    [
        (linear_regression, float_list_tspec(-1), OUT),  # Not exact.
        (linear_regression, IMG, OUT),  # Wrong ndim.
        (NormEmit("batch"), VEC, VEC),
        (CONV, float_list_tspec(3, 8, 8), OUT),  # No range.
        (CONV, image_tspec(), OUT),  # No dtype.
        (CLF, VEC, tensor_tspec()),
        (CLF, VEC, int_tensor_tspec()),  # No range.
        (CLF, VEC, seq(CLS, length=5)),  # Not 1 class.
        (linear_regression, VEC | OUT, OUT),  # 2 shapes.
    ],
)
def test_skips(rule, observ, action):
    assert rule(observ, action) is NotImplemented


def test_extra_parts():
    observ = seq(float_range_tspec(0, 1), AxisOrdering.SPATIAL, 4)
    assert linear_regression(observ, OUT)(torch.zeros(7, 4)).shape == (7, 2)


def test_consider():
    with linear_regression.consider(), CONV.consider(), MlpEmit([8]).consider():
        assert len(list(emit(VEC, OUT))) == 2
        assert len(list(emit(IMG, OUT))) == 1

    assert list(emit(VEC, OUT)) == []
