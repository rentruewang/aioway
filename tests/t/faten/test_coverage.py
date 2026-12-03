# Copyright (c) AIoWay Authors - All Rights Reserved

from aioway.t.faten import all_fatens, core_aten_ops


def test_every_core_aten_op_has_a_faten():
    fatens = {cls.OP for cls in all_fatens()}
    core = core_aten_ops()

    assert not sorted(
        op.name() for op in core - fatens
    ), "Core aten ops without a `Faten`."
    assert not sorted(
        op.name() for op in fatens - core
    ), "`Faten`s of non-core aten ops."
