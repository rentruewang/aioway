# Copyright (c) AIoWay Authors - All Rights Reserved

"Tree nodes of tensordicts."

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
    """
    A node with any number of children.

    Wrap `bodies` with `TDictList` to edit it as a list, which keeps its batching.
    """

    sub_nodes: td.TensorDictBase
    "The child nodes, keyed by their index."

    def children(self) -> list[TNode]:
        return list(TDictList(self.sub_nodes))
