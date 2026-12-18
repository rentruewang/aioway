# Copyright (c) AIoWay Authors - All Rights Reserved

"The rewriter module, on `Op` trees."

import abc
import typing

from aioway.ops import Op

__all__ = ["Rewrite"]


class Rewrite(typing.Protocol):
    @abc.abstractmethod
    def __call__(self, root: Op, /) -> Op:
        "The rewritten tree, or `NotImplemented` if the rule applies nowhere."
        raise NotImplementedError
