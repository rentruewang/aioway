# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest

from aioway.t import dict_tspec, fields_of, optional_of, seq, tdict_tspec, tensor_tspec

X = {"x": tensor_tspec()}
Y = {"y": tensor_tspec()}


@pytest.mark.parametrize(
    "tspec, fields, optional",
    [
        (tdict_tspec(X), X, None),
        (seq(tdict_tspec(X)), X, None),
        (dict_tspec(X, optional=Y), X, Y),
        (tensor_tspec(), None, None),
    ],
)
def test_fields(tspec, fields, optional):
    assert fields_of(tspec) == fields
    assert optional_of(tspec) == optional
