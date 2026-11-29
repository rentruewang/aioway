# Copyright (c) AIoWay Authors - All Rights Reserved

import operator

import pytest
import tensordict as td
import torch

from aioway._pytrees import tree_leaves, tree_map
from aioway.t import THash, TKey, TList, TSet, is_tensor_container


@pytest.fixture(
    params=[
        lambda: torch.arange(12.0).reshape(3, 4),
        lambda: torch.arange(6),
        lambda: torch.tensor([True, False, True]),
        lambda: torch.randn(2, 3).half(),
        lambda: torch.randn(2, 3, dtype=torch.float64),
        lambda: torch.randn(2, 3, dtype=torch.complex128),
        lambda: torch.tensor(3.0),
        lambda: torch.zeros(0, 2),
    ]
)
def tensor(request) -> torch.Tensor:
    return request.param()


class TestTKey:
    def test_same_content(self, tensor):
        other = tensor.clone()
        assert TKey(tensor) == TKey(other)
        assert hash(TKey(tensor)) == hash(TKey(other))

    def test_eq_tensor(self, tensor):
        assert TKey(tensor) == tensor.clone()

    def test_eq_other_type(self, tensor):
        assert TKey(tensor) != 1

    def test_different_content(self):
        a = torch.arange(6.0)
        assert TKey(a) != TKey(a + 1)

    def test_different_dtype(self):
        a = torch.arange(6)
        assert TKey(a) != TKey(a.float())

    def test_different_shape(self):
        a = torch.arange(6)
        assert TKey(a) != TKey(a.reshape(2, 3))

    def test_dedup(self):
        a = torch.arange(6.0)
        assert len({TKey(a), TKey(a.clone()), TKey(a + 1)}) == 2


class TestTHash:
    def test_same_content(self, tensor):
        assert THash()(tensor) == THash()(tensor.clone())

    def test_different_content(self):
        a = torch.arange(6.0)
        assert THash()(a) != THash()(a + 1)


# Collections ====


@pytest.fixture
def x(tensor) -> torch.Tensor:
    return tensor


@pytest.fixture
def y(tensor) -> torch.Tensor:
    "Same content as `x`, but a different tensor."

    return tensor.clone()


@pytest.fixture
def z() -> torch.Tensor:
    return torch.rand(1, 4)


def _ids(tensors) -> list[int]:
    return [id(t) for t in tensors]


class TestTList:
    @pytest.fixture
    def tlist(self, x, y) -> TList:
        return TList([x, y])

    def test_len(self, tlist, x):
        assert len(tlist) == 2
        assert len(TList()) == 0
        assert len(TList([x, x])) == 2

    def test_getitem(self, tlist, x, y):
        assert tlist[0] is x
        assert tlist[-1] is y

        with pytest.raises(IndexError):
            tlist[2]

    def test_slice(self, tlist, y):
        sliced = tlist[1:]
        assert isinstance(sliced, TList)
        assert _ids(sliced) == _ids([y])

    def test_iter(self, tlist, x, y):
        assert _ids(tlist) == _ids([x, y])
        assert _ids(reversed(tlist)) == _ids([y, x])

    def test_lookup_by_identity(self, tlist, x, y, z):
        assert x in tlist
        assert z not in tlist
        assert tlist.index(y) == 1
        assert tlist.count(x) == 1

        with pytest.raises(ValueError):
            tlist.index(z)

    def test_add(self, tlist, x, y, z):
        tlist.append(z)
        tlist.extend([x])
        tlist += [y]
        assert _ids(tlist) == _ids([x, y, z, x, y])

    def test_insert(self, tlist, x, y, z):
        tlist.insert(1, z)
        assert _ids(tlist) == _ids([x, z, y])

    def test_setitem(self, tlist, x, y, z):
        tlist[0] = z
        assert _ids(tlist) == _ids([z, y])

        tlist[1:] = [x, x]
        assert _ids(tlist) == _ids([z, x, x])

    def test_delete(self, tlist, x, y, z):
        tlist.append(z)

        del tlist[0]
        assert _ids(tlist) == _ids([y, z])

        assert tlist.pop() is z
        assert _ids(tlist) == _ids([y])

        tlist.remove(y)
        assert len(tlist) == 0

        with pytest.raises(ValueError):
            tlist.remove(y)

    def test_reverse(self, tlist, x, y):
        tlist.reverse()
        assert _ids(tlist) == _ids([y, x])

    def test_clear(self, tlist):
        tlist.clear()
        assert len(tlist) == 0

    def test_pytree(self, tlist, x, y):
        assert _ids(tree_leaves(tlist)) == _ids([x, y])

        out = tree_map(lambda t: t.clone(), tlist)
        assert isinstance(out, TList)
        assert len(out) == 2
        assert x not in out


class TestTSet:
    @pytest.fixture
    def tset(self, x, y) -> TSet:
        return TSet([x, y])

    def test_len(self, tset):
        assert len(tset) == 2
        assert len(TSet()) == 0

    def test_dedup_by_identity(self, x, y, z):
        assert _ids(TSet([z, x, y, x])) == _ids([z, x, y])

    def test_contains_by_identity(self, tset, x, z):
        assert x in tset
        assert z not in tset
        assert "x" not in tset

    def test_add(self, tset, x, y, z):
        tset.add(z)
        tset.add(x)
        assert _ids(tset) == _ids([x, y, z])

    def test_discard(self, tset, x, y):
        tset.discard(x)
        tset.discard(x)
        assert _ids(tset) == _ids([y])

    def test_remove(self, tset, x, y):
        tset.remove(x)
        assert _ids(tset) == _ids([y])

        with pytest.raises(KeyError):
            tset.remove(x)

    def test_pop(self, tset):
        popped = tset.pop()
        assert popped not in tset
        assert len(tset) == 1

    def test_clear(self, tset):
        tset.clear()
        assert len(tset) == 0

    def test_pytree(self, tset, x, y):
        assert _ids(tree_leaves(tset)) == _ids([x, y])

        out = tree_map(lambda t: t.clone(), tset)
        assert isinstance(out, TSet)
        assert len(out) == 2
        assert x not in out

    def test_compare(self, tset, x, y, z):
        assert tset == TSet([y, x])
        assert tset != TSet([x, z])
        assert TSet([x]) <= tset
        assert not (tset <= TSet([x]))
        assert tset.isdisjoint(TSet([z]))
        assert not tset.isdisjoint(TSet([x]))

    @pytest.mark.parametrize(
        "op, other, expected",
        [
            (operator.or_, [2], [0, 1, 2]),
            (operator.and_, [1, 2], [1]),
            (operator.sub, [1], [0]),
            (operator.xor, [1, 2], [0, 2]),
        ],
    )
    def test_binary_op(self, tset, x, y, z, op, other, expected):
        "`other` and `expected` index into `[x, y, z]`."

        tensors = [x, y, z]
        out = op(tset, TSet(tensors[i] for i in other))
        assert isinstance(out, TSet)
        assert _ids(out) == [id(tensors[i]) for i in expected]

    def test_inplace_op(self, tset, x, y, z):
        tset |= TSet([z])
        assert _ids(tset) == _ids([x, y, z])

        tset -= TSet([x])
        assert _ids(tset) == _ids([y, z])


# Registry ====


class _Point(td.TensorClass):
    x: torch.Tensor


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda t: t, True),
        (lambda t: TList([t]), True),
        (lambda t: TSet([t]), True),
        (lambda t: td.TensorDict(a=t), True),
        (lambda t: _Point(x=t), True),
        (lambda t: [t], False),
        (lambda t: {"a": t}, False),
        (lambda t: 1, False),
        (lambda t: None, False),
    ],
)
def test_is_tensor_container(make, expected):
    assert is_tensor_container(make(torch.ones(2))) == expected
