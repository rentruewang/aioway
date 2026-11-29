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
    TDictList,
    THash,
    TKey,
    TList,
    TNode,
    TSet,
    UnaryTNode,
    is_tensor_container,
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


# Trees ====


def _data(value: float) -> td.TensorDict:
    return td.TensorDict(x=torch.full((4, 3), float(value)), batch_size=[4])


def _leaf(value: float) -> LeafTNode:
    return LeafTNode(data=_data(value), batch_size=[4])


def _sub_nodes(*nodes: TNode) -> td.TensorDict:
    return td.TensorDict({str(i): n for i, n in enumerate(nodes)}, batch_size=[4])


def _values(nodes) -> list[float]:
    "The value each node's data was made with."

    return [node.data["x"].flatten()[0].item() for node in nodes]


class TestTDictList:
    @pytest.fixture
    def tdict(self) -> td.TensorDict:
        return _sub_nodes(_leaf(0), _leaf(1))

    def test_view(self, tdict):
        tlist = TDictList(tdict)
        assert tlist.tdict is tdict
        assert _ids(tlist) == _ids([tdict["0"], tdict["1"]])

    def test_edit_in_place(self, tdict):
        second = tdict["1"]
        third = _leaf(2)

        tlist = TDictList(tdict)
        tlist.insert(0, third)
        del tlist[1]

        assert _ids(TDictList(tdict)) == _ids([third, second])
        assert tdict.batch_size == (4,)

    def test_slice(self, tdict):
        sliced = TDictList(tdict)[1:]
        assert isinstance(sliced, TDictList)
        assert sliced.tdict.batch_size == (4,)
        assert _ids(sliced) == _ids([tdict["1"]])


class TestTNode:
    @pytest.fixture(
        params=[
            (lambda: _leaf(9), [], 1, 1),
            (
                lambda: UnaryTNode(data=_data(9), child=_leaf(0), batch_size=[4]),
                [0],
                2,
                2,
            ),
            (
                lambda: BinaryTNode(
                    data=_data(9), left=_leaf(0), right=_leaf(1), batch_size=[4]
                ),
                [0, 1],
                3,
                2,
            ),
            (
                lambda: NaryTNode(
                    data=_data(9),
                    sub_nodes=_sub_nodes(_leaf(0), _leaf(1), _leaf(2)),
                    batch_size=[4],
                ),
                [0, 1, 2],
                4,
                2,
            ),
        ]
    )
    def case(self, request):
        return request.param

    def test_construct(self, case):
        make, children, size, depth = case
        node = make()

        assert isinstance(node, TNode)
        assert node.batch_size == (4,)
        assert _values(node.children()) == children
        assert node.tree_size == size
        assert node.depth == depth

    def test_base_children(self):
        with pytest.raises(NotImplementedError):
            TNode(data=_data(0), batch_size=[4]).children()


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
        return NaryTNode(data=_data(30), sub_nodes=_sub_nodes(unary, binary), batch_size=[4])

    def test_post_order(self, tree):
        assert _values(tree.post_order()) == [0, 10, 1, 2, 20, 30]

    def test_size_and_depth(self, tree):
        assert tree.tree_size == 6
        assert tree.depth == 3

    def test_index(self, tree):
        sub = tree[:2]

        assert type(sub) is NaryTNode
        assert _values(sub.post_order()) == _values(tree.post_order())

        for node in sub.post_order():
            assert node.batch_size == (2,)
            assert node.data["x"].shape == (2, 3)

    def test_stack(self, tree):
        stacked = torch.stack([tree, tree])

        assert type(stacked) is NaryTNode
        assert [type(n) for n in stacked.post_order()] == [
            type(n) for n in tree.post_order()
        ]

        for node in stacked.post_order():
            assert node.batch_size == (2, 4)

    def test_edit_sub_nodes(self, tree):
        TDictList(tree.sub_nodes).append(_leaf(3))

        assert _values(tree.children()) == [10, 20, 3]
        assert tree.tree_size == 7
        assert tree.sub_nodes.batch_size == (4,)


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
