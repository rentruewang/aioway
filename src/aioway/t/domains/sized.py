# Copyright (c) AIoWay Authors - All Rights Reserved

"Domains with a known `shape` per example, s.t. the batch can be read off a value."

import abc

from aioway.t.attrs import Shape

from .domains import InvalidValueForDomain, PureDomain

__all__ = ["SizedMixin"]


class SizedMixin(PureDomain, abc.ABC):
    """
    A domain with a known `shape` per example.

    Batch is not part of `shape`: any leading dimensions in front of it.
    Values must have `.shape`, e.g. a tensor, `TensorDict` or tensorclass.
    """

    @property
    @abc.abstractmethod
    def shape(self) -> Shape:
        raise NotImplementedError

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def batch_size_of(self, obj, /) -> Shape:
        "The leading dimensions of `obj`, in front of the ones `shape` describes."

        shape = list(obj.shape)
        if len(shape) < self.ndim:
            raise InvalidValueForDomain(f"needs {self.ndim} dims, got {shape=}")

        return Shape.parse(shape[: len(shape) - self.ndim])
