# Copyright (c) AIoWay Authors - All Rights Reserved

"The rewriter module, on `Thunk` trees."

import abc
import typing

from aioway.ops import Thunk

__all__ = ["Rewrite"]


class Rewrite(typing.Protocol):
    @abc.abstractmethod
    def __call__(self, root: Thunk, /) -> Thunk:
        "The rewritten tree, or `NotImplemented` if the rule applies nowhere."
        raise NotImplementedError
