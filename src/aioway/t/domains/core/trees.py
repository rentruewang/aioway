# Copyright (c) AIoWay Authors - All Rights Reserved

"The tree family: a `TNode` tree, every node's `data` in `data`."

import typing

from aioway.t.cols import TNode

from .domains import (
    AnyDomain,
    Domain,
    InvalidValueForDomain,
    KindDomain,
    check_data_of,
    check_type_of,
)

__all__ = ["TreeDomain"]


class TreeDomain(KindDomain[TNode]):
    "A `TNode` tree. Replaces `TNodeDomain`."

    kind: typing.ClassVar[str] = "tree"

    data: Domain = AnyDomain()
    "The domain of every node's `data`."

    def __str__(self) -> str:
        return f"Tree[{self.data}]"

    def check_type(self, obj: TNode, /) -> None:
        if not isinstance(obj, TNode):
            raise InvalidValueForDomain(f"expected a TNode, got {type(obj).__name__}")

        for node in obj.post_order():
            check_type_of(self.data, node.data)

    def check_data(self, obj: TNode, /) -> None:
        for node in obj.post_order():
            check_data_of(self.data, node.data)

    def _is_sub_same_family(self, domain: KindDomain, /) -> bool:
        assert isinstance(domain, TreeDomain)

        return self.data.is_sub(domain.data)
