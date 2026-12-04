# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
from torch import _ops

from aioway.t import core_aten_ops


@pytest.fixture(
    params=sorted(core_aten_ops(), key=lambda op: op.name()),
    ids=lambda op: op.name(),
)
def core_aten_op(request: pytest.FixtureRequest) -> _ops.OpOverload:
    return request.param
