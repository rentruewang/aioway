# Copyright (c) AIoWay Authors - All Rights Reserved

"The tree family: a `TNode` tree, every node's `data` in `data`."

from aioway.t.cols import TNode

from .tspecs import (
    AnyTSpec,
    KindTSpec,
    TSpec,
)

__all__ = ["TreeTSpec"]


class TreeTSpec(KindTSpec[TNode]):
    "A `TNode` tree. Replaces `TNodeTSpec`."

    data: TSpec = AnyTSpec()
    "The tspec of every node's `data`."

    def __str__(self) -> str:
        return f"Tree[{self.data}]"

    def is_in(self, obj: TNode, /) -> bool:
        if not isinstance(obj, TNode):
            return False

        nodes = obj.post_order()
        return all(self.data.is_in(node.data) for node in nodes) and super().is_in(obj)
