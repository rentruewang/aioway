# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import dataclasses as dcls
import types
import typing
from collections import abc as cabc

import numpy as np
import torch

from aioway._utils import is_list_of, is_tuple_of

from ._bases import TorchAttrBase

__all__ = ["ShapeLike", "Shape", "ShapeGlob", "SizedMixin", "WrongNdim", "InexactShape"]

type GlobDim = int | types.EllipsisType

type ShapeLike = int | cabc.Iterable[int] | Shape
"Types convertible to `Shape`s. Note that `int` can be converted as well."


class WrongNdim(ValueError):
    "Raised if a value has fewer or more dims than a shape describes."


class InexactShape(ValueError):
    "Raised if a `ShapeGlob` matches more than 1 shape, where an exact `Shape` is needed."


_is_tuple_of_int = is_tuple_of(int)
_is_list_of_int = is_list_of(int)


class Shape(TorchAttrBase[torch.Size], cabc.Sequence[int]):
    """
    `Shape` represents a regular (non-jagged) array's dimensions,
    must be a `tuple` like object, and `tuple` would be used on it.

    Right now, it represents the shape of a `Tensor` **outside** the batch dimension.
    """

    __match_args__ = ("shape",)
    TYPE = torch.Size

    def __getstate__(self) -> object:
        return tuple(self._data)

    def __hash__(self):
        return hash(tuple(self._data))

    def __str__(self) -> str:
        return "[" + "x".join(map(str, self._data)) + "]"

    def __eq__(self, other: object) -> bool:
        if (result := super().__eq__(other)) is not NotImplemented:
            return result

        if isinstance(other, np.ndarray):
            return other.ndim == 1 and self == other.tolist()

        if _is_tuple_of_int(other) or _is_list_of_int(other):
            return self._data == tuple(other)

        return NotImplemented

    def __len__(self) -> int:
        return len(self._data)

    @typing.overload
    def __getitem__(self, idx: int) -> int: ...

    @typing.overload
    def __getitem__(self, idx: slice) -> typing.Self: ...

    @typing.override
    def __getitem__(self, idx):
        match idx:
            case int():
                return self._data[idx]
            case slice():
                return type(self)(self._data[idx])
            case _:
                raise TypeError(type(idx))

    @typing.override
    def __iter__(self) -> cabc.Iterator[int]:
        return iter(self._data)

    def __array__(self):
        return np.array(self._data)

    def exceeds(self, other: typing.Self):
        if self.ndim != other.ndim:
            raise ValueError

        lhs = np.asarray(self)
        rhs = np.asarray(other)

        return (lhs > rhs).any().item()

    def unsqueeze(self, dim: int):
        dims = list(self._data)
        dims.insert(dim, 1)
        return self.parse(dims)

    def set_dims(self, dims: cabc.Mapping[int, int]) -> typing.Self:
        """
        Set the dimension according to the `dims` mapping.
        Raises `ValueError` if the `dims` are not 0 <= dim < len(self).
        """

        if not all(0 <= dim < len(self) for dim in dims):
            raise ValueError(f"{dims=} contains invalid dimension values for {self=}.")

        result: list[int] = []

        for idx, size in enumerate(self):
            if idx in dims:
                result.append(dims[idx])
            else:
                result.append(size)

        return self.parse(result)

    def broadcastable(self, other: ShapeLike):
        try:
            _ = self.broadcast(other)
            return True
        except ValueError:
            return False

    def broadcast(self, other: ShapeLike):
        other = Shape.parse(other)

        try:
            result = np.broadcast_shapes(self._data, other._data)
        except ValueError as ve:
            raise ValueError(f"{self=} and {other=} cannot be broadcasted together.")

        return Shape.parse(*result)

    @property
    def shape(self):
        return self._data

    @property
    def ndim(self) -> int:
        """
        Number of dimensions in a shape.
        """
        return len(self)

    def numel(self) -> int:
        """
        Number of elements in a shape.
        """

        return self._data.numel()

    @typing.overload
    @classmethod
    def parse(cls, *dims: int) -> typing.Self: ...

    @typing.overload
    @classmethod
    def parse(cls, dim: ShapeLike, /) -> typing.Self: ...

    @classmethod
    def parse(cls, *dims) -> typing.Self:
        """
        Convenience constructor for `Shape`.

        Takes either of the following signature:

        1. `Shape.parse(*dims)`. Here dims must be integers.
        2. `Shape.parse(iterable)`. Here dims must be iterable. No additional args.
        3. `Shape.parse(Shape)`. Returns it by reference.
        """

        try:
            # `Shape.parse(*int)`.
            if _is_tuple_of_int(dims):
                return cls._shape(dims)

            # `shape(iterable)`.
            elif len(dims) == 1:
                return cls._shape(dims[0])

            raise ValueError
        except ValueError:
            raise ValueError(*dims)

    @classmethod
    def _shape(cls, dims) -> typing.Self:
        "Try converting dims to `Shape`, raise `ValueError` on failure."

        if isinstance(dims, cls):
            return dims

        if isinstance(dims, tuple | torch.Size):
            return cls(torch.Size(dims))

        if isinstance(dims, cabc.Iterable):
            dims_array = tuple(dims)

            if _is_tuple_of_int(dims_array):
                return cls(torch.Size(dims_array))

        raise ValueError


@dcls.dataclass(frozen=True)
class ShapeGlob:
    """
    A pattern of `Shape`s, e.g. `(-1, ..., 3, 2)`.

    `-1` matches any one dim, `...` zero or more dims (at most once).
    """

    dims: tuple[GlobDim, ...] = ()

    def __post_init__(self) -> None:
        if self.dims.count(...) > 1:
            raise ValueError(f"`...` at most once, got {self.dims}")

    def __str__(self) -> str:
        return "(" + ", ".join("..." if d is ... else str(d) for d in self.dims) + ")"

    def __contains__(self, shape: cabc.Sequence[int]) -> bool:
        return ShapeGlob(tuple(shape)) <= self

    def __le__(self, other: ShapeGlob) -> bool:
        "Every shape `self` matches, `other` matches too."

        pre, suf = _split(self.dims)
        other_pre, other_suf = _split(other.dims)

        if other_suf is None:
            return suf is None and _fits(pre, other_pre)

        # Fixed `self`: both ends from the same dims, not overlapping.
        if suf is None:
            return len(pre) >= len(other_pre) + len(other_suf) and _ends_fit(
                pre, pre, other_pre, other_suf
            )

        return (
            len(pre) >= len(other_pre)
            and len(suf) >= len(other_suf)
            and _ends_fit(pre, suf, other_pre, other_suf)
        )

    @property
    def exact_shape(self) -> Shape | None:
        """
        Return the `Shape` if the `ShapeGlob` only matches 1 shape, `None` otherwise.
        """

        if is_tuple_of(int)(self.dims) and all(d >= 0 for d in self.dims):
            return Shape.parse(*self.dims)
        else:
            return None

    @property
    def ndim(self) -> int | None:
        "None if `...`, i.e. any number of dims."

        return None if ... in self.dims else len(self.dims)

    @classmethod
    def parse(cls, *dims: GlobDim) -> typing.Self:
        return cls(dims)


# Util functions for globbing ====


def _split(dims: tuple[GlobDim, ...]) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    "Dims before and after `...`, None after if no `...`."

    if ... not in dims:
        return typing.cast(tuple[int, ...], dims), None

    idx = dims.index(...)
    return typing.cast(tuple[int, ...], dims[:idx]), typing.cast(
        tuple[int, ...], dims[idx + 1 :]
    )


def _ends_fit(
    pre: tuple[int, ...],
    suf: tuple[int, ...],
    other_pre: tuple[int, ...],
    other_suf: tuple[int, ...],
) -> bool:
    return _fits(pre[: len(other_pre)], other_pre) and _fits(
        suf[len(suf) - len(other_suf) :], other_suf
    )


def _fits(dims: tuple[int, ...], pattern: tuple[int, ...]) -> bool:
    return len(dims) == len(pattern) and all(
        p == -1 or d == p for d, p in zip(dims, pattern)
    )


class SizedMixin(abc.ABC):
    "Has a known `shape`, e.g. a domain's shape per example. Batch is any leading dims in front of it."

    @property
    @abc.abstractmethod
    def shape_glob(self) -> ShapeGlob:
        "No `...`, s.t. `ndim` is fixed."

        raise NotImplementedError

    @property
    def shape(self) -> Shape:
        if (shape := self.shape_glob.exact_shape) is None:
            raise InexactShape(f"{self.shape_glob} is not exact")

        return shape

    @property
    def ndim(self) -> int:
        if (ndim := self.shape_glob.ndim) is None:
            raise WrongNdim(f"{self.shape_glob} has no fixed ndim")

        return ndim

    def batch_size_of(self, obj: typing.Any, /) -> Shape:
        "The leading dims of `obj` (anything with `.shape`), in front of the ones `shape` describes."

        shape = list(obj.shape)
        if len(shape) < self.ndim:
            raise WrongNdim(f"Needs {self.ndim} dims, got {shape=}")

        return Shape.parse(shape[: len(shape) - self.ndim])
