# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import torch
from torch import nn
from torch import testing as tt

from aioway.cc import NetMorphLinearOpDeeper
from aioway.cmds import rewrite
from aioway.ops import (
    CallOp,
    ModuleCallThunk,
    ModuleThunk,
    OpFunc,
    OpThunk,
    Thunk,
    ValueOp,
    tensor_op,
    wrap_nn_op,
)
from aioway.t import fake_mode


def x() -> Thunk:
    return tensor_op(torch.randn(2, 4)).thunk()


def block(input: Thunk, *middle: nn.Module) -> Thunk:
    "Linear, a shape-preserving middle, Linear."

    h = wrap_nn_op(nn.Linear(4, 8), input)

    for module in middle or [nn.ReLU()]:
        h = wrap_nn_op(module, h)

    return wrap_nn_op(nn.Linear(8, 4), h)


def add(left: Thunk, right: Thunk) -> OpThunk:
    return CallOp(torch.add).thunk(left, right)


def types(op: Thunk) -> list[type[nn.Module]]:
    return [type(o.net) for o in op.post_order() if isinstance(o, ModuleThunk)]


def deeper(root: Thunk, *middle: type[nn.Module]) -> Thunk:
    rule = NetMorphLinearOpDeeper(middle=middle or (nn.ReLU,))
    return rewrite(OpFunc(root), using=rule).output


# Rule ====


def test_rule_no_match():
    assert NetMorphLinearOpDeeper()(block(x(), nn.Tanh())) is NotImplemented


def test_rule_single_dep():
    # `join` reads both branches, so no chain runs through it.
    first = ModuleCallThunk(func=nn.Linear(4, 4), args=(x(),), kwargs={})
    join = ModuleCallThunk(func=nn.Bilinear(4, 4, 4), args=(first, x()), kwargs={})
    root = ModuleCallThunk(func=nn.Linear(4, 4), args=(join,), kwargs={})

    assert NetMorphLinearOpDeeper(middle=(nn.Bilinear,))(root) is NotImplemented


def test_rewriter_no_match():
    with pytest.raises(LookupError):
        deeper(block(x(), nn.Tanh()))


# Rewriting ====


def test_rewrite_deepens():
    result = deeper(block(x()))

    assert types(result) == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]


def test_rewrite_inside_chain():
    # A `Linear` before the block, a `Tanh` after it.
    stem = wrap_nn_op(nn.Linear(3, 4), tensor_op(torch.randn(2, 3)).thunk())
    root = wrap_nn_op(nn.Tanh(), block(stem))

    result = deeper(root)

    assert types(result) == [
        nn.Linear,
        nn.Linear,
        nn.ReLU,
        nn.Linear,
        nn.ReLU,
        nn.Linear,
        nn.Tanh,
    ]

    inserted = [o.net for o in result.post_order() if isinstance(o, ModuleThunk)][3]
    assert (inserted.in_features, inserted.out_features) == (8, 8)


def test_rewrite_longer_middle():
    result = deeper(block(x(), nn.LayerNorm(8), nn.ReLU()), nn.LayerNorm, nn.ReLU)

    assert types(result) == [
        nn.Linear,
        nn.LayerNorm,
        nn.ReLU,
        nn.Linear,
        nn.LayerNorm,
        nn.ReLU,
        nn.Linear,
    ]


def test_rewrite_keeps_value():
    root = add(block(x()), x())

    tt.assert_close(deeper(root)(), root())


def test_rewrite_thunks():
    h = ModuleCallThunk(func=nn.Linear(4, 8), args=(x(),), kwargs={})
    h = ModuleCallThunk(func=nn.ReLU(), args=(h,), kwargs={})
    root = ModuleCallThunk(func=nn.Linear(8, 4), args=(h,), kwargs={})

    result = deeper(root)

    assert types(result) == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    tt.assert_close(result(), root())


def test_rewrite_keeps_original():
    root = block(x())
    before = types(root)

    deeper(root)

    assert types(root) == before


def test_rewrite_keeps_input():
    root = block(x())

    result = deeper(root)

    [before] = [
        o
        for o in root.post_order()
        if isinstance(o, OpThunk) and isinstance(o.op, ValueOp)
    ]
    [after] = [
        o
        for o in result.post_order()
        if isinstance(o, OpThunk) and isinstance(o.op, ValueOp)
    ]
    assert after is before


def test_rewrite_fake_mode():
    with fake_mode():
        result = deeper(block(x()))

    assert types(result) == [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]


def test_rewrite_keeps_other_branch():
    root = add(block(x()), wrap_nn_op(nn.Tanh(), x()))

    result = deeper(root)

    assert isinstance(result, OpThunk) and isinstance(result.op, CallOp)
    assert result.args[1] is root.args[1]


def test_rewrite_first_branch_only():
    root = add(block(x()), block(x()))

    result = deeper(root)

    assert isinstance(result, OpThunk) and isinstance(result.op, CallOp)
    assert len(types(result.args[0])) == 5
    assert result.args[1] is root.args[1]


def test_rewrite_keeps_sharing():
    shared = block(x())
    root = add(shared, shared)

    result = deeper(root)

    assert isinstance(result, OpThunk) and isinstance(result.op, CallOp)
    assert result.args[0] is result.args[1]
    assert len(types(result.args[0])) == 5


def test_rewrite_keeps_side_consumer():
    # The side branch reads the middle, which feeds the second `Linear` too.
    middle = wrap_nn_op(nn.ReLU(), wrap_nn_op(nn.Linear(4, 8), x()))
    side = wrap_nn_op(nn.Tanh(), middle)
    root = add(wrap_nn_op(nn.Linear(8, 4), middle), wrap_nn_op(nn.Linear(8, 4), side))

    result = deeper(root)

    assert isinstance(result, OpThunk) and isinstance(result.op, CallOp)
    assert result.args[1] is root.args[1]
    tt.assert_close(result(), root())
