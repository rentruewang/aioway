# Copyright (c) AIoWay Authors - All Rights Reserved

"Rules: the first rule that `handles` an item computes the result."

import abc
import typing

__all__ = ["Rule"]


class Rule[I = typing.Any, O = typing.Any](abc.ABC):
    "A rule that computes `O` from the `I` items it `handles`."

    @abc.abstractmethod
    def __call__(self, item: I, /) -> O:
        raise NotImplementedError

    @abc.abstractmethod
    def handles(self, item: I, /) -> bool:
        "Whether this rule applies to `item`."

        raise NotImplementedError
