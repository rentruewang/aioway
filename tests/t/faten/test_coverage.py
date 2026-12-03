# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect

import pytest

from aioway._signs import Sign
from aioway.t.faten import Faten, all_fatens, core_aten_ops


def test_every_core_aten_op_has_a_faten():
    fatens = {cls.OP for cls in all_fatens()}
    core = core_aten_ops()

    assert not sorted(
        op.name() for op in core - fatens
    ), "Core aten ops without a `Faten`."
    assert not sorted(
        op.name() for op in fatens - core
    ), "`Faten`s of non-core aten ops."


@pytest.mark.parametrize(
    "faten",
    sorted(all_fatens(), key=lambda cls: cls.__name__),
    ids=lambda cls: cls.__name__,
)
def test_faten_fields_match_schema(faten: type[Faten]):
    schema = Sign.from_callable(faten.OP)
    fields = Sign(inspect.signature(faten))

    assert [(p.name, p.kind) for p in fields.param_list] == [
        (p.name, p.kind) for p in schema.param_list
    ]
