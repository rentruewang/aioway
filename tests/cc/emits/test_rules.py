# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch

from aioway.cc.emits import (
    ClfLogitHeadEmit,
    EmitKey,
    ImageRegressorEmit,
    MlpEmit,
    NormEmit,
    emit,
    layer_norm_emit,
    linear_regression,
)
from aioway.t import (
    AxisOrdering,
    dtype_tspec,
    float_list_tspec,
    float_range_list_tspec,
    float_range_tspec,
    image_tspec,
    int_range_tspec,
    int_tensor_tspec,
    range_tspec,
    seq,
    sized_tspec,
    tensor_tspec,
)

VEC = float_list_tspec(4)
OUT = float_list_tspec(2)
IMG = float_range_list_tspec(0, 1, 3, 8, 8)
CLS = int_range_tspec(0, 9)
UNIT = range_tspec(0, 1)
CONV = ImageRegressorEmit([5], [3], [1])
CLF = ClfLogitHeadEmit(linear_regression)
OP = linear_regression(VEC, OUT)


@pytest.mark.parametrize(
    "rule, observ, action, ins, outs",
    [
        (linear_regression, VEC, OUT, (7, 4), (7, 2)),
        (MlpEmit([8]), VEC, OUT, (7, 4), (7, 2)),
        (layer_norm_emit, VEC, VEC, (7, 4), (7, 4)),
        (layer_norm_emit, VEC & UNIT, UNIT & VEC, (7, 4), (7, 4)),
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


A, B, C = dtype_tspec(torch.float32), range_tspec(0, 1), sized_tspec(4)


@pytest.mark.parametrize(
    "key, observ, ok",
    [
        (A, A, True),
        (A, A & B, True),
        (A & B, A, False),
        (A | B, A, True),
        (A | B, B | A, True),
        (A, A | B, False),
        (A & (B | C), A & C, True),
        (A & B, (A & B) | C, False),
        (sized_tspec(4), sized_tspec(5), False),
        (sized_tspec(-1), sized_tspec(4), False),
    ],
)
def test_matches(key, observ, ok):
    emitter = EmitKey(observ=key, action=A).register(lambda observ, action: OP)
    assert (emitter(observ, A) is OP) == ok
    assert emitter(observ, dtype_tspec(torch.int64)) is NotImplemented

    with emitter.consider():
        assert len(list(emit(observ, A))) == ok


def test_consider():
    with linear_regression.consider(), CONV.consider(), MlpEmit([8]).consider():
        assert len(list(emit(VEC, OUT))) == 2
        assert len(list(emit(IMG, OUT))) == 1

    assert list(emit(VEC, OUT)) == []
