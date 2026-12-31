# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing
import weakref

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway._signs import Param
from aioway.ops import (
    Op,
    Thunk,
    call_thunk,
    check_tspecs,
    exec_thunk,
    func_from_lines,
    func_from_thunk,
    func_input_thunk,
    tensor_op,
    tensor_thunk,
    thunk,
    value_thunk,
)
from aioway.t import float_tensor_tspec, int_tensor_tspec


class _Counter:
    "Execution count, compared by identity (not part of the config)."

    calls = 0


class SumCountOp(Op):
    "Sums `value` and its args, counts executions."

    def __init__(self, value: int = 0) -> None:
        super().__init__()
        self.value = value
        self.counter = _Counter()

    @property
    def calls(self) -> int:
        return self.counter.calls

    @typing.override
    def forward(self, *children):
        self.counter.calls += 1
        return torch.tensor(self.value) + sum(children)


def sum_count(value: int = 0, children=(), op: type[SumCountOp] = SumCountOp) -> Thunk:
    return thunk(op(value), *children)


def test_same_thunk_once():
    "Same thunk, run once."
    shared = sum_count(1)
    root = sum_count(0, [sum_count(2, [shared]), sum_count(3, [shared])])
    assert exec_thunk(root) == 7
    assert shared.op.calls == 1


def test_equal_op_multi_thunks():
    "2 equal calls run separately, so 2 dropouts differ."
    x = inp("x")
    drop = nn.Dropout(0.5)
    a = call_thunk(drop, (x,))
    b = call_thunk(drop, (x,))
    func = func_from_thunk(call_thunk(torch.sub, (a, b)))
    assert func(torch.ones(1000)).any()


def test_frees():
    "Results are freed after their last use."
    outs: list[weakref.ref] = []
    alive: list[int] = []

    def spy(x):
        alive.append(sum(o() is not None for o in outs))
        out = x + 1
        outs.append(weakref.ref(out))
        return out

    x = inp("x")
    line = x
    for _ in range(10):
        line = call_thunk(spy, (line,))

    assert func_from_thunk(line)(torch.tensor(0)) == 10

    # A chain only ever needs the previous result.
    assert max(alive) == 1


def test_lines_run_unread():
    "A line nobody reads still runs."
    x = inp("x")
    unread = sum_count(1)
    assert func_from_lines([x, unread, sum_count(2, [x])])(torch.tensor(1)) == 3
    assert unread.op.calls == 1


def test_lines_match_trace():
    "Both factories give the same lines."
    x = inp("x")
    out = sum_count(1, [x])
    assert func_from_lines([x, out]).lines == func_from_thunk(out).lines


@pytest.mark.parametrize("idxs", [[], [1], [1, 0], [0, 0]])
def test_bad_lines(idxs: list[int]):
    "Empty, missing dep, wrong order, twice."
    x = inp("x")
    lines = [x, sum_count(1, [x])]
    with pytest.raises(ValueError):
        func_from_lines(lines[i] for i in idxs)


def test_call_inline():
    "`thunk(f)` is 1 call, `f.inline` is its lines, same result."
    y = inp("y")
    func = func_from_thunk(sum_count(1, [inp("x")]))
    call = thunk(func, y)
    inline = func.inline(y)

    assert call.op is func
    assert isinstance(inline.op, SumCountOp)
    for output in call, inline:
        assert func_from_thunk(output)(torch.tensor(2)) == 3


def test_call_renders():
    "A called `Func` prints as a member."
    func = func_from_thunk(sum_count(1, [inp("x")]))
    assert "return self.func_1(y)" in str(func_from_thunk(thunk(func, inp("y"))))


def inp(name: str) -> Thunk:
    return func_input_thunk(Param(name), int_tensor_tspec())


def test_func_name():
    assert func_from_thunk(inp("a")).__name__ == "<lambda>"

    f = func_from_thunk(sum_count(0, [inp("a"), inp("b")]), "f")
    assert f.__name__ == "f"
    assert f.apply(torch.tensor(1), torch.tensor(2)).__name__ == "f"

    with pytest.raises(TypeError):
        func_from_thunk(inp("a"), typing.cast(str, 1))


def test_func_signature():
    f = func_from_thunk(sum_count(0, [inp("a"), inp("b")]))
    assert list(inspect.signature(f).parameters) == ["a", "b"]


def test_func_call():
    f = func_from_thunk(sum_count(0, [inp("a"), sum_count(0, [inp("b"), inp("c")])]))
    one = torch.tensor(1)
    two = torch.tensor(2)
    three = torch.tensor(3)
    assert f(one, two, three) == 6
    assert f(a=one, b=two, c=three) == 6


def test_func_dedup_input():
    x = inp("x")
    thunk = sum_count(0, [x, x])

    # (x, x) would have signature (x)
    assert list(func_from_thunk(thunk).__tspec_sign__.params) == ["x"]


def test_func_input_mismatch():
    x = inp("x")

    # Same name, different param.
    diff_param = sum_count(
        0,
        [x, func_input_thunk(Param("x", default=0), int_tensor_tspec())],
    )
    with pytest.raises(TypeError, match="same name"):
        func_from_thunk(diff_param)

    # Same name, different typ.
    diff_typ = sum_count(0, [x, func_input_thunk(Param("x")), float_tensor_tspec()])
    with pytest.raises(TypeError, match="same name"):
        func_from_thunk(diff_typ)


def test_func_bad_args():
    func = func_from_thunk(inp("a"))
    with pytest.raises(TypeError):
        func()


def test_func_checks_input():
    "Inputs are checked, called directly or as a line."
    func = func_from_thunk(inp("a"))
    with check_tspecs(), pytest.raises(AssertionError):
        func(torch.tensor(1.0))

    # Lazily, as a nested line.
    with check_tspecs(), pytest.raises(AssertionError):
        exec_thunk(thunk(func, tensor_thunk(torch.tensor(1.0))))


def test_func_returns():
    with check_tspecs():
        assert (
            func_from_thunk(inp("a"), returns=int_tensor_tspec())(torch.tensor(1)) == 1
        )
    with check_tspecs(), pytest.raises(AssertionError):
        func_from_thunk(inp("a"), returns=float_tensor_tspec())(torch.tensor(1))


def test_unsigned_unchecked():
    with check_tspecs():
        assert exec_thunk(sum_count(1)) == 1


def test_unchecked_outside():
    assert func_from_thunk(inp("a"))(torch.tensor(1.0)) == 1.0


def test_func_no_stale_result():
    "Calls don't share results."
    f = func_from_thunk(sum_count(0, [inp("a"), inp("b")]))
    assert f(torch.tensor(1), torch.tensor(2)) == 3
    assert f(torch.tensor(3), torch.tensor(4)) == 7


def test_thunk_not_callable():
    "Only a `Func` runs a `Thunk`."
    assert not callable(sum_count(1))


def test_func_module():
    layer = nn.Linear(2, 3)
    x = torch.randn(1, 2)
    f = func_from_thunk(
        call_thunk(
            func=layer,
            args=(func_input_thunk(Param("x"), float_tensor_tspec()),),
            kwargs={},
        )
    )

    f_params = set(f.parameters())
    layer_params = set(layer.parameters())
    assert f_params == layer_params
    tt.assert_close(f(x), layer(x))


def test_func_apply_equal_inputs():
    # Two equal, separate inputs.
    f = func_from_thunk(sum_count(0, [inp("x"), inp("x")]))
    g = f.apply(value_thunk(1))

    # Every `x` is bound, so nothing is left in the signature.
    assert list(g.__tspec_sign__.params) == []


def test_thunk_binds():
    with pytest.raises(TypeError):
        thunk(tensor_op())
