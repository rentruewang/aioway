# Copyright (c) AIoWay Authors - All Rights Reserved

"Lists of tensors: `TList` (loose items) and `TArr` (concatenated chunks)."

import typing
from collections import abc as cabc

import numpy as np
import tensordict as td
import torch

from aioway._pytrees import (
    PyTreeFlatten,
    PyTreeFlattenWithKey,
    PyTreeMixin,
    SequenceKey,
)

from .regs import register_tensor_container

__all__ = ["TDictList", "TList", "TArr"]


class TDictList[T](cabc.MutableSequence[T]):
    """
    The `TList` where the field init is transparent.

    This is useful when we have to "bypass" the fact
    that `TList` is not transparent to `td.TensorClass`,
    exposing a `TList` interface while storing the data directly.

    `TList` uses this under the hood to the logic is not duplicate.
    """

    def __init__(self, tdict: td.TensorDictBase, /) -> None:
        self._tdict = tdict
        "The items, keyed by their index."

    @property
    def tdict(self) -> td.TensorDictBase:
        "The backing tensordict."

        return self._tdict

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)})"

    def __len__(self) -> int:
        return len(self._tdict.keys())

    def __iter__(self) -> cabc.Iterator[T]:
        for i in range(len(self)):
            yield self._tdict[str(i)]

    def __contains__(self, value: object) -> bool:
        return any(item is value for item in self)

    @typing.overload
    def __getitem__(self, i: int) -> T: ...

    @typing.overload
    def __getitem__(self, i: slice) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self._from_list(list(self)[i])

        return self._tdict[self._key(i)]

    def __setitem__(self, i, value) -> None:
        if isinstance(i, slice):
            tensors = list(self)
            tensors[i] = value
            self._reset(tensors)
            return

        self._tdict[self._key(i)] = value

    def __delitem__(self, i: int | slice) -> None:
        "O(n)."

        items = list(self)
        del items[i]
        self._reset(items)

    def insert(self, index: int, value: T) -> None:
        "O(n)."

        items = list(self)
        items.insert(index, value)
        self._reset(items)

    def append(self, value: T) -> None:
        "O(1), the mixin calls `insert`."

        self._tdict[str(len(self))] = value

    def clear(self) -> None:
        "O(n), the mixin pops one at a time."

        self._reset([])

    def index(self, value: object, start: int = 0, stop: int | None = None) -> int:
        for i in range(len(self))[start:stop]:
            if self[i] is value:
                return i

        raise ValueError(f"{type(self).__name__}.index(value): value not in list.")

    def count(self, value: object) -> int:
        return sum(item is value for item in self)

    @property
    def batch_size(self) -> torch.Size:
        return self.tdict.batch_size

    @property
    def shape(self) -> torch.Size:
        return self.batch_size

    def to(self, device: torch.device | int | str) -> typing.Self:
        self.tdict.to(device)
        return self

    def _key(self, i: int) -> str:
        "Normalizes negative indices, raises `IndexError` if out of range."

        return str(range(len(self))[i])

    def _reset(self, items: list[T]) -> None:
        "Renumber the keys to be `items`."

        for key in list(self._tdict.keys()):
            del self._tdict[key]

        self.extend(items)

    def _from_list(self, items: list[T]) -> typing.Self:
        "A new list of the same type, with the same batch size and device."

        tdict = td.TensorDict(
            {str(i): item for i, item in enumerate(items)},
            batch_size=self._tdict.batch_size,
            device=self._tdict.device,
        )
        return type(self)(tdict)


@register_tensor_container
class TList(PyTreeMixin, TDictList[torch.Tensor]):
    """
    Conceptually, a `list[torch.Tensor]`.
    A loose collection of non homogeneous tensors, each tensor is one item,
    e.g. shapes `[3], [3], [1]` give `len` 3. See `TArr` for the concatenated view.

    This is backed by a `td.TensorDict` where `key` = index and `val` is the tensor.

    Lookups (`in`, `index`, `count`, `remove`) are by identity.
    """

    def __init__(self, tensors: cabc.Iterable[torch.Tensor] = (), /) -> None:
        super().__init__(td.TensorDict())
        self.extend(tensors)

    @typing.override
    def _from_list(self, items: list[torch.Tensor]) -> typing.Self:
        return type(self)(items)

    def _tree_flatten(self) -> PyTreeFlatten:
        return list(self), None

    def _tree_flatten_with_keys(self) -> PyTreeFlattenWithKey:
        key: typing.Any = SequenceKey
        return [(key(i), t) for i, t in enumerate(self)], None

    @classmethod
    def _tree_unflatten(cls, children: cabc.Iterable, context) -> typing.Self:
        return cls(children)


class TArr:
    """
    Conceptually, `torch.cat(chunks)` without copying, chunks are homogeneous outside dim 0.
    E.g. shapes `[3, 5], [3, 5], [1, 5]` give `len` 7, each item of shape `[5]` (`TList` gives 3).

    Backed by `TDictList`, the first (data) dim moved to last,
    s.t. the shared `shape[1:]` is the `td.TensorDict.batch_size`.

    For get / set item, the items are gotten one by one, then stacked.
    Future optimization is possible.
    """

    def __init__(self, chunks: cabc.Sequence[torch.Tensor], /) -> None:
        if not chunks:
            raise ValueError("Needs at least 1 chunk.")

        self._chunks = TDictList[torch.Tensor](
            td.TensorDict(batch_size=chunks[0].shape[1:])
        )
        self._lens: list[int] = []
        "The length of each chunk."

        # This has logic to handle internal tensordicts.
        for chunk in chunks:
            self.extend(chunk)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(len={len(self)}, chunks={len(self._chunks)})"

    def __len__(self) -> int:
        return sum(self._lens)

    @typing.overload
    def __getitem__(self, i: int) -> torch.Tensor: ...

    @typing.overload
    def __getitem__(self, i: slice | list[int]) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, int):
            loc = self._locate(i)
            return self._chunks[loc.chunk][..., loc.offset]

        # Copies the rows into 1 chunk.
        rows = [self[j] for j in self._indices(i)]
        return type(self)([torch.stack(rows) if rows else self._empty_chunk()])

    def __setitem__(self, i: int | slice | list[int], value: torch.Tensor) -> None:
        "Replace rows in place, never resizes. Writes through to the original chunks."

        if isinstance(i, int):
            loc = self._locate(i)
            self._chunks[loc.chunk][..., loc.offset] = value
            return

        # Iteratively call `.__setitem__(int)`.

        indices = self._indices(i)
        if len(value) != len(indices):
            raise ValueError(f"Expected {len(indices)} rows. Got {len(value)}.")

        for j, row in zip(indices, value):
            self[j] = row

    def append(self, row: torch.Tensor, /) -> None:
        "Add 1 row, as a chunk of length 1."

        self.extend(row[None])

    def extend(self, chunk: torch.Tensor, /) -> None:
        "Add `chunk` of shape `[n, *shape]` as a new entry."

        shape = self._chunks.tdict.batch_size
        if chunk.ndim != len(shape) + 1 or chunk.shape[1:] != shape:
            raise ValueError(
                f"Expected shape `[n, *{list(shape)}]`. Got {list(chunk.shape)}."
            )

        # TensorDict has `.batch_size`, but it requires first few dims to be the same, and don't care about last few dims.
        # Here we are the opposite, last few dims is the same, first dim can be different.
        # So, we do `movedim` last to first.
        self._chunks.append(chunk.movedim(0, -1))
        self._lens.append(len(chunk))

    def _locate(self, i: int) -> _Loc:
        # Normalizes negative indices, raises `IndexError` if out of range.
        i = range(len(self))[i]
        ends = np.cumsum(self._lens)
        chunk = int(np.searchsorted(ends, i, side="right"))
        return _Loc(chunk, i - (int(ends[chunk - 1]) if chunk else 0))

    def _indices(self, i: slice | list[int]) -> list[int]:
        r = range(len(self))
        return list(r[i]) if isinstance(i, slice) else [r[j] for j in i]

    def _empty_chunk(self) -> torch.Tensor:
        "A chunk of length 0, same shape, dtype and device."

        ref = self._chunks[0]
        shape = self._internal_shape
        return torch.empty(0, *shape, dtype=ref.dtype, device=ref.device)

    @property
    def _internal_shape(self):
        return self._chunks.batch_size

    @property
    def shape(self) -> torch.Size:
        return torch.Size([len(self), *self._internal_shape])

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def to(self, device: torch.device | int | str) -> typing.Self:
        self._chunks.to(device)
        return self


class _Loc(typing.NamedTuple):
    chunk: int
    "Which chunk."

    offset: int
    "The row inside the chunk."
