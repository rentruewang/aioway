# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect

import pytest
from torch import _ops

from aioway._signs import Sign
from aioway.t import FATEN_FLOPS, core_aten_ops, op_to_faten


@pytest.fixture(
    params=sorted(core_aten_ops(), key=lambda op: op.name()),
    ids=lambda op: op.name(),
)
def core_aten_op(request: pytest.FixtureRequest) -> _ops.OpOverload:
    return request.param


def test_faten_has_op(core_aten_op: _ops.OpOverload):
    "Each core aten op of the installed `torch` has a `Faten`."

    assert op_to_faten(core_aten_op) is not None


def test_faten_same_signature(core_aten_op: _ops.OpOverload):
    "Test the Faten IR implementations signature for peace of mind."

    schema = Sign.from_callable(core_aten_op)
    faten = op_to_faten(core_aten_op)
    assert faten is not None

    fields = Sign(inspect.signature(faten))

    assert list(fields.params) == list(schema.params)


def test_faten_flops_implemented(core_aten_op: _ops.OpOverload):
    "Each core aten op has its own `FATEN_FLOPS` handler, not the default."

    assert op_to_faten(core_aten_op) in FATEN_FLOPS.implemented_ops
