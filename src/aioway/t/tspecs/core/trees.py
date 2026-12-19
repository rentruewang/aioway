# Copyright (c) AIoWay Authors - All Rights Reserved

"The tree family: a `TNode` tree, every node's `data` in `data`."

from aioway.t.cols import TNode

from .tspecs import (
    AnyTSpec,
    InvalidValueForTSpec,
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

    def check_type(self, obj: TNode, /) -> None:
        if not isinstance(obj, TNode):
            raise InvalidValueForTSpec(f"expected a TNode, got {type(obj).__name__}")

        for node in obj.post_order():
            self.data.check_type(node.data)

        super().check_type(obj)

    def check_data(self, obj: TNode, /) -> None:
        for node in obj.post_order():
            self.data.check_data(node.data)

        super().check_data(obj)
