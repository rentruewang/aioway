# Copyright (c) AIoWay Authors - All Rights Reserved

import inspect
import typing

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway._signs import call_param, call_sign_from_names
from aioway.ops import (
    DagOpExec,
    FuncInputOp,
    GatherOp,
    ModuleCallOp,
    Op,
    OpFunc,
    Thunk,
    TrainStepOp,
    ValueOp,
    direct_op_exec,
    executor,
    func_input,
    set_executor,
    tensor_op,
)
from aioway.ops.layers import LinearOp, SameShapeLossOp
from aioway.t import float_tensor_tspec, int_tensor_tspec

_DEFAULT_EXEC = executor()
"The default executor, to check it's restored."


class SumCountOp(Op):
    "Sums its args plus `value`, counts executions."

    def __init__(self, value: int = 0) -> None:
        super().__init__()
        self.value = value
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def forward(self, *xs):
        self._calls += 1
        return torch.tensor(self.value) + sum(xs)


def sum_count(value: int = 0, children=(), op_cls=SumCountOp) -> Thunk:
    return op_cls(value).thunk(*children)


type CachedExec = DagOpExec


@pytest.fixture(params=[DagOpExec], ids=lambda c: c.__name__)
def exec_cls(request: pytest.FixtureRequest) -> type[CachedExec]:
    "The executors that execute each `Thunk` at most once per evaluation."
    return request.param


def test_default_executor():
    assert executor() is direct_op_exec


def test_default_no_cache():
    op = sum_count(1)
    op()
    op()
    assert op.op.calls == 2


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
    op = sum_count(1)
    with set_executor(exec_cls()):
        assert op() == 1
        assert op() == 1
    assert op.op.calls == 2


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
        def forward(self, *xs):
            alive.append(len(dag._results))
            return super().forward(*xs)

    op = sum_count(1, op_cls=SpyOp)
    for _ in range(10):
        op = sum_count(0, [op], op_cls=SpyOp)

    with set_executor(dag):
        assert op() == 1

    # A chain only ever needs the previous result, freed once looked up.
    assert max(alive) == 0
    assert len(dag._results) == 0


def test_dag_error_cleans_up():
    dag = DagOpExec()

    class FailOp(SumCountOp):
        def forward(self, *xs):
            raise RuntimeError

    op = sum_count(0, [sum_count(1), sum_count(op_cls=FailOp)])
    with set_executor(dag), pytest.raises(RuntimeError):
        op()

    assert len(dag._results) == 0


def test_dag_build_order():
    model = nn.Linear(2, 1)
    x, x2 = torch.randn(4, 2), torch.randn(4, 2)
    loss = SameShapeLossOp(nn.MSELoss()).thunk(
        LinearOp(model).thunk(tensor_op(x).thunk()),
        tensor_op(torch.zeros(4, 1)).thunk(),
    )

    # Built before / after the step: they see the old / new weights.
    before = LinearOp(model).thunk(tensor_op(x2).thunk())
    step = TrainStepOp(model, torch.optim.SGD(model.parameters(), lr=1.0)).thunk(loss)
    after = LinearOp(model).thunk(tensor_op(x2.clone()).thunk())

    with torch.no_grad():
        old = model(x2)

    with set_executor(DagOpExec()):
        got_after, _, got_before = GatherOp().thunk(after, step, before)()

    with torch.no_grad():
        new = model(x2)

    tt.assert_close(got_before, old)
    tt.assert_close(got_after, new)
    assert not torch.allclose(old, new)


def inp(name: str) -> Thunk:
    return func_input(name, int_tensor_tspec())


def test_func_name():
    assert OpFunc(inp("a")).__name__ == "<lambda>"

    f = OpFunc(sum_count(0, [inp("a"), inp("b")]), "f")
    assert f.__name__ == "f"
    assert f.apply(torch.tensor(1), torch.tensor(2)).__name__ == "f"

    with pytest.raises(TypeError):
        OpFunc(inp("a"), typing.cast(str, 1))


def test_func_signature():
    f = OpFunc(sum_count(0, [inp("a"), inp("b")]))
    assert list(inspect.signature(f).parameters) == ["a", "b"]


def test_func_call():
    f = OpFunc(sum_count(0, [inp("a"), sum_count(0, [inp("b"), inp("c")])]))
    one = torch.tensor(1)
    two = torch.tensor(2)
    three = torch.tensor(3)
    assert f(one, two, three) == 6
    assert f(a=one, b=two, c=three) == 6


def test_func_dedup_input():
    x = inp("x")
    op = sum_count(0, [x, x])

    # (x, x) would have signature (x)
    assert OpFunc(op).signature == call_sign_from_names(["x"])


def test_func_input_mismatch():
    x = inp("x")

    # Same name, different param.
    diff_param = sum_count(
        0,
        [x, FuncInputOp(call_param("x", default=0), int_tensor_tspec()).thunk()],
    )
    with pytest.raises(TypeError, match="same name"):
        OpFunc(diff_param)

    # Same name, different typ.
    diff_typ = sum_count(0, [x, func_input("x"), float_tensor_tspec()])
    with pytest.raises(TypeError, match="same name"):
        OpFunc(diff_typ)


def test_func_bad_args():
    func = OpFunc(inp("a"))
    with pytest.raises(TypeError):
        func()


def test_func_no_stale_result(exec_cls: type[CachedExec]):
    f = OpFunc(sum_count(0, [inp("a"), inp("b")]))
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
    f = OpFunc(ModuleCallOp(layer).thunk(func_input("x", float_tensor_tspec())))

    f_params = set(f.module.parameters())
    layer_params = set(layer.parameters())
    assert f_params == layer_params
    tt.assert_close(f(x), layer(x))


def test_func_apply_equal_inputs():
    # Two equal, separate inputs.
    f = OpFunc(sum_count(0, [inp("x"), inp("x")]))
    g = f.apply(ValueOp(1).thunk())

    # Every `x` is bound, so nothing is left in the signature.
    assert g.signature == call_sign_from_names([])
