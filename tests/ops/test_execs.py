# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import inspect
import typing
from collections import abc as cabc

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway._signs import call_param, call_sign_from_names
from aioway.ops import (
    DagOpExec,
    FuncInputThunk,
    GatherThunk,
    LazyCacheOpExec,
    ModuleCallThunk,
    OpFunc,
    TensorThunk,
    Thunk,
    TrainStepThunk,
    TSpecCheckOpExec,
    ValueThunk,
    direct_op_exec,
    executor,
    set_executor,
)
from aioway.ops._utils import exec_nested_ops
from aioway.ops.layers import LinearThunk, SameShapeLossThunk
from aioway.t import AnyTSpec, TSpec, float_tensor_tspec, int_tensor_tspec

_DEFAULT_EXEC = executor()
"The default executor, to check it's restored."


class SumCountThunk(Thunk):
    "Sums its children (or returns `value` if none) and counts executions."

    value: int = 0
    children: list = dcls.field(default_factory=list)
    calls: int = dcls.field(default=0, compare=False)

    @property
    @typing.override
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        return [AnyTSpec() for _ in self.__deps__]

    @typing.override
    def _infer_tspec(self):
        return AnyTSpec()

    @typing.override
    def execute(self):
        self.calls += 1
        return torch.tensor(self.value) + sum(exec_nested_ops(self.children))


type CachedExec = LazyCacheOpExec | DagOpExec


@pytest.fixture(params=[LazyCacheOpExec, DagOpExec], ids=lambda c: c.__name__)
def exec_cls(request: pytest.FixtureRequest) -> type[CachedExec]:
    "The executors that execute each `Thunk` at most once per evaluation."
    return request.param


def test_default_executor():
    default = executor()
    assert isinstance(default, TSpecCheckOpExec)
    assert default.fallback is direct_op_exec


def test_default_no_cache():
    op = SumCountThunk(1)
    op()
    op()
    assert op.calls == 2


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
    op = SumCountThunk(1)
    with set_executor(exec_cls()):
        assert op() == 1
        assert op() == 1
    assert op.calls == 2


def test_lazy_cache_cleanup():
    cache = LazyCacheOpExec()
    with set_executor(cache):
        SumCountThunk(1)()
    assert len(cache) == 0


def test_cached_shared_dep(exec_cls: type[CachedExec]):
    shared = SumCountThunk(1)
    root = SumCountThunk(0, [SumCountThunk(2, [shared]), SumCountThunk(3, [shared])])
    with set_executor(exec_cls()):
        assert root() == 7
    assert shared.calls == 1


def test_cache_op(exec_cls: type[CachedExec]):
    shared = SumCountThunk(1)
    root = SumCountThunk(0, [shared, shared])
    with exec_cls.enable() as cache:
        assert executor() is cache
        assert root() == 2
    assert executor() == _DEFAULT_EXEC
    assert shared.calls == 1


def test_dag_frees_results():
    dag = DagOpExec()
    alive: list[int] = []

    class SpyThunk(SumCountThunk):
        def execute(self):
            alive.append(len(dag._results))
            return super().execute()

    op = SpyThunk(1)
    for _ in range(10):
        op = SpyThunk(0, [op])

    with set_executor(dag):
        assert op() == 1

    # A chain only ever needs the previous result.
    assert max(alive) == 1
    assert len(dag._results) == 0


def test_dag_error_cleans_up():
    dag = DagOpExec()

    class FailThunk(SumCountThunk):
        def execute(self):
            raise RuntimeError

    op = SumCountThunk(0, [SumCountThunk(1), FailThunk()])
    with set_executor(dag), pytest.raises(RuntimeError):
        op()

    assert len(dag._results) == 0


def test_dag_build_order():
    model = nn.Linear(2, 1)
    x, x2 = torch.randn(4, 2), torch.randn(4, 2)
    loss = SameShapeLossThunk(
        nn.MSELoss(), LinearThunk(model, TensorThunk(x)), TensorThunk(torch.zeros(4, 1))
    )

    # Built before / after the step: they see the old / new weights.
    before = LinearThunk(model, TensorThunk(x2))
    step = TrainStepThunk(loss, model, torch.optim.SGD(model.parameters(), lr=1.0))
    after = LinearThunk(model, TensorThunk(x2.clone()))

    with torch.no_grad():
        old = model(x2)

    with set_executor(DagOpExec()):
        got_after, _, got_before = GatherThunk((after, step, before))()

    with torch.no_grad():
        new = model(x2)

    tt.assert_close(got_before, old)
    tt.assert_close(got_after, new)
    assert not torch.allclose(old, new)


def inp(name: str) -> FuncInputThunk:
    return FuncInputThunk(param=call_param(name), tspec=int_tensor_tspec())


def test_func_name():
    assert OpFunc(inp("a")).__name__ == "<lambda>"

    f = OpFunc(SumCountThunk(0, [inp("a"), inp("b")]), "f")
    assert f.__name__ == "f"
    assert f.apply(torch.tensor(1), torch.tensor(2)).__name__ == "f"

    with pytest.raises(TypeError):
        OpFunc(inp("a"), typing.cast(str, 1))


def test_func_signature():
    f = OpFunc(SumCountThunk(0, [inp("a"), inp("b")]))
    assert list(inspect.signature(f).parameters) == ["a", "b"]


def test_func_call():
    f = OpFunc(SumCountThunk(0, [inp("a"), SumCountThunk(0, [inp("b"), inp("c")])]))
    one = torch.tensor(1)
    two = torch.tensor(2)
    three = torch.tensor(3)
    assert f(one, two, three) == 6
    assert f(a=one, b=two, c=three) == 6


def test_func_dedup_input():
    x = inp("x")
    op = SumCountThunk(0, [x, x])

    # (x, x) would have signature (x)
    assert OpFunc(op).signature == call_sign_from_names(["x"])


def test_func_input_mismatch():
    x = inp("x")

    # Same name, different param.
    diff_param = SumCountThunk(
        0,
        [x, FuncInputThunk(param=call_param("x", default=0), tspec=int_tensor_tspec())],
    )
    with pytest.raises(TypeError, match="same name"):
        OpFunc(diff_param)

    # Same name, different typ.
    diff_typ = SumCountThunk(
        0, [x, FuncInputThunk(param=call_param("x")), float_tensor_tspec()]
    )
    with pytest.raises(TypeError, match="same name"):
        OpFunc(diff_typ)


def test_func_bad_args():
    func = OpFunc(inp("a"))
    with pytest.raises(TypeError):
        func()


def test_func_no_stale_result(exec_cls: type[CachedExec]):
    f = OpFunc(SumCountThunk(0, [inp("a"), inp("b")]))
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
    f = OpFunc(
        ModuleCallThunk(
            func=layer,
            args=(FuncInputThunk(call_param("x"), tspec=float_tensor_tspec()),),
            kwargs={},
        )
    )

    f_params = set(f.module.parameters())
    layer_params = set(layer.parameters())
    assert f_params == layer_params
    tt.assert_close(f(x), layer(x))


def test_func_apply_equal_inputs():
    # Two equal, separate inputs.
    f = OpFunc(SumCountThunk(0, [inp("x"), inp("x")]))
    g = f.apply(ValueThunk(1))

    # Every `x` is bound, so nothing is left in the signature.
    assert g.signature == call_sign_from_names([])
