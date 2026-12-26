# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway._signs import Param
from aioway.ops import (
    DagOpExec,
    Function,
    Op,
    Thunk,
    call_thunk,
    check_tspecs,
    direct_op_exec,
    executor,
    func_input_thunk,
    set_executor,
    tensor_op,
    tensor_thunk,
    train_step_thunk,
    tuple_gather_thunk,
    value_thunk,
)
from aioway.ops.layers import LinearOp, SameShapeLossOp
from aioway.t import float_tensor_tspec, int_tensor_tspec

_DEFAULT_EXEC = executor()
"The default executor, to check it's restored."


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
    return op(value).thunk(*children)


type CachedExec = DagOpExec


@pytest.fixture(params=[DagOpExec], ids=lambda c: c.__name__)
def exec_cls(request: pytest.FixtureRequest) -> type[CachedExec]:
    "The executors that execute each `Thunk` at most once per evaluation."
    return request.param


def test_default_executor():
    assert executor() is direct_op_exec


def test_default_no_cache():
    thunk = sum_count(1)
    thunk()
    thunk()
    assert thunk.op.calls == 2


def test_set_executor(exec_cls: type[CachedExec]):
    cache = exec_cls()
    with set_executor(cache) as got:
        assert got is cache
        assert executor() is cache
    assert executor() == _DEFAULT_EXEC


def test_set_executor_error(exec_cls: type[CachedExec]):
    cache = exec_cls()
    with pytest.raises(RuntimeError), set_executor(cache):
        raise RuntimeError
    assert executor() == _DEFAULT_EXEC


def test_cached_per_evaluation(exec_cls: type[CachedExec]):
    thunk = sum_count(1)
    with set_executor(exec_cls()):
        assert thunk() == 1
        assert thunk() == 1
    assert thunk.op.calls == 2


def test_cached_shared_dep(exec_cls: type[CachedExec]):
    shared = sum_count(1)
    root = sum_count(0, [sum_count(2, [shared]), sum_count(3, [shared])])
    with set_executor(exec_cls()):
        assert root() == 7
    assert shared.op.calls == 1


def test_cache_op(exec_cls: type[CachedExec]):
    shared = sum_count(1)
    root = sum_count(0, [shared, shared])
    with exec_cls.enable() as cache:
        assert executor() is cache
        assert root() == 2
    assert executor() == _DEFAULT_EXEC
    assert shared.op.calls == 1


def test_dag_frees_results():
    dag = DagOpExec()
    alive: list[int] = []

    class SpyOp(SumCountOp):
        def forward(self, *children):
            alive.append(len(dag._results))
            return super().forward(*children)

    thunk = sum_count(1, op=SpyOp)
    for _ in range(10):
        thunk = sum_count(0, [thunk], op=SpyOp)

    with set_executor(dag):
        assert thunk() == 1

    # A chain only ever needs the previous result (freed before `forward` here).
    assert max(alive) <= 1
    assert len(dag._results) == 0


def test_dag_error_cleans_up():
    dag = DagOpExec()

    class FailOp(SumCountOp):
        def forward(self, *children):
            raise RuntimeError

    thunk = sum_count(0, [sum_count(1), sum_count(op=FailOp)])
    with set_executor(dag), pytest.raises(RuntimeError):
        thunk()

    assert len(dag._results) == 0


def test_dag_build_order():
    model = nn.Linear(2, 1)
    x, x2 = torch.randn(4, 2), torch.randn(4, 2)
    loss = SameShapeLossOp(nn.MSELoss()).thunk(
        LinearOp(model).thunk(tensor_thunk(x)),
        tensor_thunk(torch.zeros(4, 1)),
    )

    # Built before / after the step: they see the old / new weights.
    before = LinearOp(model).thunk(tensor_thunk(x2))
    step = train_step_thunk(loss, torch.optim.SGD(model.parameters(), lr=1.0))
    after = LinearOp(model).thunk(tensor_thunk(x2.clone()))

    with torch.no_grad():
        old = model(x2)

    with set_executor(DagOpExec()):
        got_after, _, got_before = tuple_gather_thunk(after, step, before)()

    with torch.no_grad():
        new = model(x2)

    tt.assert_close(got_before, old)
    tt.assert_close(got_after, new)
    assert not torch.allclose(old, new)


def inp(name: str) -> Thunk:
    return func_input_thunk(Param(name), int_tensor_tspec())


def test_func_name():
    assert Function(inp("a")).__name__ == "<lambda>"

    f = Function(sum_count(0, [inp("a"), inp("b")]), "f")
    assert f.__name__ == "f"
    assert f.apply(torch.tensor(1), torch.tensor(2)).__name__ == "f"

    with pytest.raises(TypeError):
        Function(inp("a"), typing.cast(str, 1))


def test_func_signature():
    f = Function(sum_count(0, [inp("a"), inp("b")]))
    assert list(inspect.signature(f).parameters) == ["a", "b"]


def test_func_call():
    f = Function(sum_count(0, [inp("a"), sum_count(0, [inp("b"), inp("c")])]))
    one = torch.tensor(1)
    two = torch.tensor(2)
    three = torch.tensor(3)
    assert f(one, two, three) == 6
    assert f(a=one, b=two, c=three) == 6


def test_func_dedup_input():
    x = inp("x")
    thunk = sum_count(0, [x, x])

    # (x, x) would have signature (x)
    assert list(Function(thunk).__tspec_sign__.params) == ["x"]


def test_func_input_mismatch():
    x = inp("x")

    # Same name, different param.
    diff_param = sum_count(
        0,
        [x, func_input_thunk(Param("x", default=0), int_tensor_tspec())],
    )
    with pytest.raises(TypeError, match="same name"):
        Function(diff_param)

    # Same name, different typ.
    diff_typ = sum_count(0, [x, func_input_thunk(Param("x")), float_tensor_tspec()])
    with pytest.raises(TypeError, match="same name"):
        Function(diff_typ)


def test_func_bad_args():
    func = Function(inp("a"))
    with pytest.raises(TypeError):
        func()


def test_func_checks_input():
    func = Function(inp("a"))
    with check_tspecs(), pytest.raises(AssertionError):
        func(torch.tensor(1.0))

    # Lazily, as a nested node (`Function.thunk` inlines instead).
    with check_tspecs(), pytest.raises(AssertionError):
        Op.thunk(func, tensor_thunk(torch.tensor(1.0)))()


def test_func_returns():
    with check_tspecs():
        assert Function(inp("a"), returns=int_tensor_tspec())(torch.tensor(1)) == 1
    with check_tspecs(), pytest.raises(AssertionError):
        Function(inp("a"), returns=float_tensor_tspec())(torch.tensor(1))


def test_unsigned_unchecked():
    with check_tspecs():
        assert sum_count(1)() == 1


def test_unchecked_outside():
    assert Function(inp("a"))(torch.tensor(1.0)) == 1.0


def test_func_no_stale_result(exec_cls: type[CachedExec]):
    f = Function(sum_count(0, [inp("a"), inp("b")]))
    # This enable should have no effect.
    with exec_cls.enable():
        assert f(torch.tensor(1), torch.tensor(2)) == 3
        assert f(torch.tensor(3), torch.tensor(4)) == 7


def test_func_input_without_exec():
    x = inp("x")
    with pytest.raises(RuntimeError):
        x()


def test_func_module():
    layer = nn.Linear(2, 3)
    x = torch.randn(1, 2)
    f = Function(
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
    f = Function(sum_count(0, [inp("x"), inp("x")]))
    g = f.apply(value_thunk(1))

    # Every `x` is bound, so nothing is left in the signature.
    assert list(g.__tspec_sign__.params) == []


def test_thunk_binds():
    with pytest.raises(TypeError):
        tensor_op().thunk()
