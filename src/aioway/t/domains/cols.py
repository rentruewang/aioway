# Copyright (c) AIoWay Authors - All Rights Reserved

"Domains of tensor containers: lists, sets, trees."

from collections import abc as cabc

from aioway.t.attrs import ShapeGlob, SizedMixin
from aioway.t.cols import TList, TNode, TSet

from .domains import InvalidValueForDomain, PureDomain
from .tensors import ListDomain

__all__ = ["TListDomain", "TSetDomain", "TNodeDomain"]


class TListDomain(SizedMixin, ListDomain):
    "A `TList` whose items are all in `inner`, each its own tensor."

    @property
    def __extends__(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    @property
    def shape_glob(self) -> ShapeGlob:
        "Every dim is batch."
        return ShapeGlob()

    def check_type(self, obj: TList, /) -> None:
        super().check_type(obj)
        if not isinstance(obj, TList):
            raise InvalidValueForDomain(f"expected a TList, got {type(obj).__name__}")

        for item in obj:
            self.inner.check_type(item)

    def check_data(self, obj: TList, /) -> None:
        super().check_data(obj)
        for item in obj:
            self.inner.check_data(item)


class TSetDomain(SizedMixin, PureDomain[TSet]):
    "A `TSet` whose items are all in `inner`."

    inner: PureDomain = PureDomain()
    "The type for the elements."

    @property
    def __extends__(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    @property
    def shape_glob(self) -> ShapeGlob:
        "Every dim is batch."
        return ShapeGlob()

    def check_type(self, obj: TSet, /) -> None:
        super().check_type(obj)
        if not isinstance(obj, TSet):
            raise InvalidValueForDomain(f"expected a TSet, got {type(obj).__name__}")

        for item in obj:
            self.inner.check_type(item)

    def check_data(self, obj: TSet, /) -> None:
        super().check_data(obj)
        for item in obj:
            self.inner.check_data(item)


class TNodeDomain(SizedMixin, PureDomain[TNode]):
    "A `TNode` tree whose every node's `data` is in `data`."

    data: PureDomain = PureDomain()
    "The domain of each node's `data`, usually a `TDictDomain`."

    @property
    def __extends__(self) -> cabc.Sequence[PureDomain]:
        return [PureDomain()]

    @property
    def shape_glob(self) -> ShapeGlob:
        "Every dim is batch."
        return ShapeGlob()

    def check_type(self, obj: TNode, /) -> None:
        super().check_type(obj)
        if not isinstance(obj, TNode):
            raise InvalidValueForDomain(f"expected a TNode, got {type(obj).__name__}")

        for node in obj.post_order():
            self.data.check_type(node.data)

    def check_data(self, obj: TNode, /) -> None:
        super().check_data(obj)
        for node in obj.post_order():
            self.data.check_data(node.data)
