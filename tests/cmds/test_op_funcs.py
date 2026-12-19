# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect

import numpy as np
import pytest
import torch
from torch import testing as tt

from aioway._signs import call_param
from aioway.cmds import Cmd, op_cmd
from aioway.io import IdxDset
from aioway.ops import CallThunk, FuncInputThunk, GatherThunk, OpFunc
from aioway.t import InvalidValueForTSpec, NotNullTSpec


class _Tensors(IdxDset):
    "A tensor as an `IdxDset`, indexed along the first dim."

    def __init__(self, data: torch.Tensor) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def __getitems__(self, idx):
        return self.data[torch.as_tensor(idx)]

    @property
    def __tspec__(self):
        return NotNullTSpec()


def _inp(name: str) -> FuncInputThunk:
    return FuncInputThunk(param=call_param(name), tspec=NotNullTSpec())


@pytest.fixture
def func() -> OpFunc:
    return OpFunc(CallThunk(torch.add, (_inp("a"), _inp("b")), {}), "add")


@pytest.fixture
def add(func: OpFunc) -> Cmd:
    return op_cmd(func)


def _arange(n: int) -> _Tensors:
    return _Tensors(torch.arange(n, dtype=torch.float))


def test_signature_matches_func(func: OpFunc, add: Cmd):
    assert inspect.signature(add) == inspect.signature(func)


def test_name_matches_func(add: Cmd):
    assert add.__name__ == "add"


def test_lazy_getitems(add: Cmd):
    out = add(_arange(5), _arange(5))
    assert len(out) == 5
    tt.assert_close(out.__getitems__([1, 3]), torch.tensor([2.0, 6.0]))


def test_getitem_is_single_item(add: Cmd):
    out = add(_arange(5), _arange(5))
    tt.assert_close(out[2], torch.tensor(4.0))


def test_keyword_args(add: Cmd):
    out = add(b=_arange(3), a=_arange(3))
    tt.assert_close(out.__getitems__([0, 1, 2]), torch.tensor([0.0, 2.0, 4.0]))


def test_non_dset_arg_passes_through(add: Cmd):
    out = add(_arange(3), torch.tensor(10.0))
    tt.assert_close(out.__getitems__([0, 2]), torch.tensor([10.0, 12.0]))


def test_length_mismatch_raises(add: Cmd):
    with pytest.raises(ValueError):
        add(_arange(3), _arange(4))


def test_no_dset_raises(add: Cmd):
    with pytest.raises(ValueError):
        add(torch.tensor(1.0), torch.tensor(2.0))


def test_bad_args_raise(add: Cmd):
    with pytest.raises(TypeError):
        add(_arange(3))


def test_gather_output():
    pair = op_cmd(OpFunc(GatherThunk((_inp("a"), _inp("b"))), "pair"))
    a, b = pair(_arange(3), _Tensors(torch.zeros(3))).__getitems__([0, 2])
    tt.assert_close(a, torch.tensor([0.0, 2.0]))
    tt.assert_close(b, torch.zeros(2))


class TestMaterialize:
    def test_matches_lazy(self, add: Cmd):
        lazy = add(_arange(7), _arange(7))
        eager = lazy.materialize(batch_size=3)
        assert len(eager) == 7
        tt.assert_close(eager.__getitems__([0, 4, 6]), lazy.__getitems__([0, 4, 6]))
        tt.assert_close(eager[5], lazy[5])

    def test_container(self):
        # `torch.frexp` gives a `(mantissa, exponent)` named tuple, row wise.
        frexp = op_cmd(OpFunc(CallThunk(torch.frexp, (_inp("a"),), {}), "frexp"))
        lazy = frexp(_arange(5))
        eager = lazy.materialize(batch_size=2)
        idx = np.array([0, 3, 4])
        tt.assert_close(tuple(eager.__getitems__(idx)), tuple(lazy.__getitems__(idx)))
        tt.assert_close(tuple(eager[3]), tuple(lazy[3]))

    @pytest.mark.parametrize("batch_size", [1, 3, 7, 100])
    def test_len_tspec(self, add: Cmd, batch_size: int):
        lazy = add(_arange(7), _arange(7))
        eager = lazy.materialize(batch_size=batch_size)
        assert len(eager) == len(lazy)
        assert eager.__tspec__ == lazy.__tspec__
        tt.assert_close(eager[-1], lazy[6])

    def test_gather(self):
        pair = op_cmd(OpFunc(GatherThunk((_inp("a"), _inp("b"))), "pair"))
        lazy = pair(_arange(5), _Tensors(torch.zeros(5)))
        eager = lazy.materialize(batch_size=2)
        idx = np.array([4, 1])
        tt.assert_close(tuple(eager.__getitems__(idx)), tuple(lazy.__getitems__(idx)))

    def test_non_tensor_raises(self):
        # `tolist` gives floats, not tensors.
        tolist = op_cmd(
            OpFunc(CallThunk(torch.Tensor.tolist, (_inp("a"),), {}), "tolist")
        )
        with pytest.raises(InvalidValueForTSpec):
            tolist(_arange(3)).materialize(batch_size=2)
