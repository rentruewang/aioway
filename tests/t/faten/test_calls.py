# Copyright (c) AIoWay Authors - All Rights Reserved

import torch

from aioway.t import fake_mode, to_fake
from aioway.t.faten.calls import FATEN_CALL
from aioway.t.faten.ir import (
    FatenIndexTensor,
    FatenLocalScalarDenseDefault,
    FatenMmDefault,
    FatenNonzeroDefault,
    FatenUniform_Default,
)


def _fake(*shape: int, dtype=torch.float32) -> torch.Tensor:
    return to_fake(torch.zeros(shape, dtype=dtype))


def test_unknown_call():
    with fake_mode():
        out = FATEN_CALL(FatenMmDefault(_fake(2, 3), _fake(3, 4)))

    assert out.shape == (2, 4)


def test_nonzero_worst_case():
    with fake_mode():
        out = FATEN_CALL(FatenNonzeroDefault(_fake(4, 3)))

    assert out.shape == (12, 2)
    assert out.dtype == torch.long


def test_bool_mask_worst_case():
    x = _fake(4, 3, 5)

    with fake_mode():
        full = FATEN_CALL(FatenIndexTensor(x, [_fake(4, 3, dtype=torch.bool)]))
        cols = FATEN_CALL(FatenIndexTensor(x, [None, _fake(3, dtype=torch.bool)]))

    assert full.shape == (12, 5)
    assert cols.shape == (4, 3, 5)


def test_int_index():
    with fake_mode():
        out = FATEN_CALL(FatenIndexTensor(_fake(4, 3), [_fake(2, dtype=torch.long)]))

    assert out.shape == (2, 3)


def test_local_scalar_dense_placeholder():
    with fake_mode():
        out = FATEN_CALL(FatenLocalScalarDenseDefault(_fake(dtype=torch.float32)))

    assert out == 0.0


def test_uniform_call():
    # `from` is passed back under its schema name.
    with fake_mode():
        out = FATEN_CALL(FatenUniform_Default(_fake(2, 3), -1.0, 1.0))

    assert out.shape == (2, 3)
