# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect

import pytest
from torch import _ops

from aioway._signs import Sign
from aioway.t.faten import all_fatens, core_aten_ops
from aioway.t.faten.flops import FATEN_FLOPS


@pytest.fixture(
    params=sorted(core_aten_ops(), key=lambda op: op.name()),
    ids=lambda op: op.name(),
)
def core_aten_op(request: pytest.FixtureRequest) -> _ops.OpOverload:
    return request.param


def _fatens():
    return {cls.OP: cls for cls in all_fatens()}


def test_faten_has_op(core_aten_op: _ops.OpOverload):
    "Each core aten op of the installed `torch` has a `Faten`."

    assert core_aten_op in _fatens()


def test_faten_same_signature(core_aten_op: _ops.OpOverload):
    "Test the Faten IR implementations signature for peace of mind."

    schema = Sign.from_callable(core_aten_op)
    fields = Sign(inspect.signature(_fatens()[core_aten_op]))

    assert list(fields.params) == list(schema.params)


def test_faten_flops_implemented(core_aten_op: _ops.OpOverload):
    "Each core aten op has its own `FATEN_FLOPS` handler, not the default."

    assert core_aten_op not in FATEN_FLOPS.default_ops
