# Copyright (c) AIoWay Authors - All Rights Reserved

"`TDictList` (items in a tensordict) and `TCat` (concatenated chunks)."

import bisect
import typing
from collections import abc as cabc

import tensordict as td
import torch

from .regs import register_tensor_container

__all__ = ["TDictList", "TCat"]


@register_tensor_container
class TDictList[T](cabc.MutableSequence[T]):
    """
    A list interface over a `td.TensorDict`, keyed by index.
    Used where the items must stay inside a `td.TensorClass` field, e.g. `TNode.sub_nodes`.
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
class TCat[I: torch.Tensor | td.TensorDictBase | td.TensorClass]:
    """
    Conceptually, `torch.cat(chunks)` without copying. View only, rows cannot be replaced.
    An item `I` is a `torch.Tensor`, `td.TensorDictBase` or `td.TensorClass`, indexed directly.
    The chunks are homogeneous outside dim 0, e.g. shapes `[3, 5], [3, 5], [1, 5]`
    give `len` 7, each item of shape `[5]`.
    """

    def __init__(self, chunks: cabc.Iterable[I] = (), /) -> None:
        self._chunks: list[I] = []
        self._ends: list[int] = []
        "The end (exclusive) of each chunk, cumulative."

        for chunk in chunks:
            self.extend(chunk)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(len={len(self)}, chunks={len(self._chunks)})"

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    @typing.overload
    def __getitem__(self, i: int) -> I: ...

    @typing.overload
    def __getitem__(self, i: slice | list[int]) -> typing.Self: ...

    def __getitem__(self, i):
        if isinstance(i, int):
            chunk, offset = self._locate(i)
            return chunk[offset]

        # Copies the rows into 1 chunk.
        rows: list[typing.Any] = [self[j] for j in self._indices(i)]
        return type(self)([torch.stack(rows)] if rows else [])

    def append(self, row: I, /) -> None:
        "Add 1 row, as a chunk of length 1."

        self.extend(typing.cast(I, row.unsqueeze(0)))

    def extend(self, chunk: I, /) -> None:
        "Add `chunk` of shape `[n, *shape]` as a new entry, no copy."

        if self._chunks and chunk.shape[1:] != (shape := self._chunks[0].shape[1:]):
            raise ValueError(
                f"Expected shape `[n, *{list(shape)}]`. Got {list(chunk.shape)}."
            )

        self._chunks.append(chunk)
        self._ends.append(len(self) + len(chunk))

    @property
    def chunks(self) -> list[I]:
        return self._chunks

    def to(self, device: torch.device | int | str) -> typing.Self:
        self._chunks = [typing.cast(I, chunk.to(device)) for chunk in self._chunks]
        return self

    def _locate(self, i: int) -> tuple[I, int]:
        "The chunk and the row offset inside it. Raises `IndexError` if out of range."

        i = range(len(self))[i]
        chunk = bisect.bisect_right(self._ends, i)
        start = self._ends[chunk - 1] if chunk else 0
        return self._chunks[chunk], i - start

    def _indices(self, i: slice | list[int]) -> list[int]:
        r = range(len(self))
        return list(r[i]) if isinstance(i, slice) else [r[j] for j in i]

    @property
    def shape(self) -> torch.Size:
        return torch.Size([len(self), *self._chunks[0].shape[1:]])

    @property
    def ndim(self) -> int:
        return len(self.shape)
