# Copyright (c) AIoWay Authors - All Rights Reserved

"Tree nodes of tensordicts."

import dataclasses as dcls
from collections import abc as cabc

import tensordict as td

from .lists import TDictList

__all__ = ["TNode", "LeafTNode", "UnaryTNode", "BinaryTNode", "NaryTNode"]


class TNode(td.TensorClass):
    "A node in a tree, holding `data`."

    data: td.TensorDictBase
    "The data of this node."

    def children(self) -> list["TNode"]:
        "The child nodes, in order."

        raise NotImplementedError

    def post_order(self) -> cabc.Iterator["TNode"]:
        "All nodes in this tree, children before their parent."

        for child in self.children():
            yield from child.post_order()

        yield self

    @property
    def tree_size(self) -> int:
        "The number of nodes in this tree, including `self`."

        return 1 + sum(child.tree_size for child in self.children())

    @property
    def depth(self) -> int:
        "The number of levels in this tree, a leaf is 1."

        return 1 + max((child.depth for child in self.children()), default=0)


class LeafTNode(TNode):
    "A node with no children."

    def children(self) -> list[TNode]:
        return []


class UnaryTNode(TNode):
    "A node with 1 child."

    child: TNode
    "The child node."

    def children(self) -> list[TNode]:
        return [self.child]


class BinaryTNode(TNode):
    "A node with 2 children."

    left: TNode
    "The left child node."

    right: TNode
    "The right child node."

    def children(self) -> list[TNode]:
        return [self.left, self.right]


class NaryTNode(TNode):
    "A node with any number of children."

    _sub_nodes: td.TensorDictBase = dcls.field(repr=False)
    "The child nodes, keyed by their index."

    # Overwrites `__init__`, `TensorClass` ignores `init=False` in class args.
    def __init__(self, data: td.TensorDictBase, nodes: cabc.Iterable[TNode]) -> None:
        self.data = data
        self._sub_nodes = td.TensorDict(
            {str(i): node for i, node in enumerate(nodes)},
            batch_size=data.batch_size,
            device=data.device,
        )
        self.batch_size = data.batch_size

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"data={self.data!r}, "
            f"sub_nodes={self.sub_nodes!r}, "
            f"batch_size={list(self.batch_size)})"
        )

    @property
    def sub_nodes(self) -> TDictList[TNode]:
        "The child nodes as a list, edited in place, which keeps the batching."

        return TDictList(self._sub_nodes)

    def children(self) -> list[TNode]:
        return list(self.sub_nodes)
