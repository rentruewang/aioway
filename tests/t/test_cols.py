# Copyright (c) AIoWay Authors - All Rights Reserved

import operator

import pytest
import tensordict as td
import torch

from aioway._pytrees import tree_leaves, tree_map
from aioway.t import (
    BinaryTNode,
    LeafTNode,
    NaryTNode,
    TArr,
    THash,
    TKey,
    TList,
    TSet,
    UnaryTNode,
    is_tensor_container,
    is_tensor_or_none_container,
)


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

    def test_dict(self):
        a = {"x": torch.arange(3), "y": torch.ones(2)}
        b = {"x": torch.arange(3), "y": torch.ones(2)}
        assert TKey(a) == TKey(b)
        assert hash(TKey(a)) == hash(TKey(b))

    def test_dict_different_keys(self):
        x = torch.arange(3)
        assert TKey({"x": x}) != TKey({"y": x})

    def test_tensordict(self):
        a = td.TensorDict(x=torch.arange(3), y=torch.ones(3))
        assert TKey(a) == TKey(a.clone())
        assert hash(TKey(a)) == hash(TKey(a.clone()))
        assert TKey(a) != TKey(a + 1)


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


class TestTArr:
    @pytest.fixture
    def chunks(self) -> list[torch.Tensor]:
        return [
            torch.arange(15.0).view(3, 5),
            torch.arange(15.0, 30.0).view(3, 5),
            torch.arange(30.0, 35.0).view(1, 5),
        ]

    @pytest.fixture
    def tarr(self, chunks) -> TArr:
        return TArr(chunks)

    def test_len_vs_tlist(self, chunks, tarr):
        assert len(tarr) == 7
        assert len(TList(chunks)) == 3

    def test_matches_cat(self, chunks, tarr):
        cat = torch.cat(chunks)
        for i in range(len(tarr)):
            assert torch.equal(tarr[i], cat[i])

    def test_negative_index(self, chunks, tarr):
        assert torch.equal(tarr[-1], torch.cat(chunks)[-1])

    def test_out_of_range(self, tarr):
        with pytest.raises(IndexError):
            tarr[7]

    @pytest.mark.parametrize("s", [slice(2, 6), slice(None, None, -2), slice(5, 2)])
    def test_slice(self, chunks, tarr, s):
        sliced = tarr[s]
        expected = torch.cat(chunks)[list(range(7)[s])]
        assert isinstance(sliced, TArr)
        assert len(sliced) == len(expected)
        for i in range(len(sliced)):
            assert torch.equal(sliced[i], expected[i])

    def test_list_index(self, chunks, tarr):
        idx = [6, 0, -1, 3]
        got = tarr[idx]
        expected = torch.cat(chunks)[idx]
        assert len(got) == 4
        for i in range(len(got)):
            assert torch.equal(got[i], expected[i])

    def test_list_index_out_of_range(self, tarr):
        with pytest.raises(IndexError):
            tarr[[0, 7]]

    def test_setitem_int(self, tarr):
        tarr[4] = torch.full((5,), -1.0)
        assert torch.equal(tarr[4], torch.full((5,), -1.0))

    @pytest.mark.parametrize("i", [slice(2, 5), [6, 0, 3]])
    def test_setitem_many(self, tarr, i):
        n = len(tarr[i])
        value = -torch.arange(n * 5.0).view(n, 5)
        tarr[i] = value
        got = tarr[i]
        for k in range(n):
            assert torch.equal(got[k], value[k])
        assert len(tarr) == 7

    def test_setitem_length_mismatch_raises(self, tarr):
        with pytest.raises(ValueError):
            tarr[2:5] = torch.zeros(2, 5)

    def test_append(self, chunks, tarr):
        tarr.append(torch.full((5,), -1.0))
        assert len(tarr) == 8
        assert torch.equal(tarr[-1], torch.full((5,), -1.0))
        assert torch.equal(tarr[6], torch.cat(chunks)[6])

    def test_extend(self, chunks, tarr):
        tarr.extend(torch.zeros(2, 5))
        assert len(tarr) == 9
        assert torch.equal(tarr[8], torch.zeros(5))
        assert torch.equal(tarr[6], torch.cat(chunks)[6])

    @pytest.mark.parametrize(
        "bad", [torch.zeros(2, 4), torch.zeros(5), torch.zeros(1, 5, 1)]
    )
    def test_extend_invalid_raises(self, tarr, bad):
        with pytest.raises(ValueError):
            tarr.extend(bad)

    def test_1d_chunks(self):
        tarr = TArr([torch.arange(3), torch.arange(3, 4)])
        assert len(tarr) == 4
        assert tarr[3].item() == 3

    @pytest.mark.parametrize(
        "chunks",
        [
            [],
            [torch.zeros(3, 5), torch.zeros(1, 4)],
            [torch.zeros(3, 5), torch.zeros(3)],
        ],
    )
    def test_invalid_raises(self, chunks):
        with pytest.raises(ValueError):
            TArr(chunks)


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


# Trees ====


def _data(value: float) -> td.TensorDict:
    return td.TensorDict(x=torch.full((4, 3), float(value)), batch_size=[4])


def _leaf(value: float) -> LeafTNode:
    return LeafTNode(data=_data(value), batch_size=[4])


def _values(nodes) -> list[float]:
    "The value each node's data was made with."

    return [node.data["x"].flatten()[0].item() for node in nodes]


class TestTree:
    @pytest.fixture
    def tree(self) -> NaryTNode:
        """
        30
        ├── 10
        │   └── 0
        └── 20
            ├── 1
            └── 2
        """

        unary = UnaryTNode(data=_data(10), child=_leaf(0), batch_size=[4])
        binary = BinaryTNode(
            data=_data(20), left=_leaf(1), right=_leaf(2), batch_size=[4]
        )
        return NaryTNode(_data(30), [unary, binary])

    def test_post_order(self, tree):
        assert _values(tree.post_order()) == [0, 10, 1, 2, 20, 30]

    def test_size_and_depth(self, tree):
        assert tree.tree_size == 6
        assert tree.depth == 3

    def test_index(self, tree):
        sub = tree[:2]
        assert sub.batch_size == (2,)
        assert _values(sub.post_order()) == _values(tree.post_order())

    def test_stack(self, tree: td.TensorDict):
        stacked: td.TensorDict = torch.stack([tree, tree])
        assert stacked.batch_size == (2, 4)
        assert _values(stacked.post_order()) == _values(tree.post_order())

    def test_append_child(self, tree):
        tree.sub_nodes.append(_leaf(3))
        assert _values(tree.children()) == [10, 20, 3]
        assert tree.tree_size == 7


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
        (lambda t: [t, 1], False),
        (lambda t: 1, False),
        (lambda t: None, False),
    ],
)
def test_is_tensor_container(make, expected):
    assert is_tensor_container(make(torch.ones(2))) == expected


@pytest.mark.parametrize(
    "make, expected",
    [
        (lambda t: t, True),
        (lambda t: td.TensorDict(a=t), True),
        (lambda t: (t, None), True),
        (lambda t: {"a": None}, True),
        (lambda t: [t, 1], False),
        (lambda t: None, False),
    ],
)
def test_is_tensor_or_none_container(make, expected):
    assert is_tensor_or_none_container(make(torch.ones(2))) == expected
