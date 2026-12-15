# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import typing
from collections import abc as cabc

import numpy as np
from torch.utils import data as du

from aioway._utils import IntArray
from aioway.t import Domain

__all__ = ["Dset", "IdxDset", "IterDset", "SinkDset", "DatasetIdxDset"]


class Dset[T](abc.ABC):
    """
    A `Dset` supports conversion to `du.Dataset`.

    It does not provide any additional functionality, but improves the API usage.
    """

    @property
    @abc.abstractmethod
    def __domain__(self) -> Domain:
        "The domain of the data."

        raise NotImplementedError

    @property
    def collate_fn(self) -> cabc.Callable[..., typing.Any] | None:
        """
        Overwrite this function if `__getitems__` gives an output
        that cannot be handled by default collate.
        """

        return None

    @abc.abstractmethod
    def to_dataset(self) -> du.Dataset[T]:
        """
        The dataset that this `Dset` converts to.
        """

        raise NotImplementedError

    def to_dataloader(self, **kwargs) -> du.DataLoader[T]:
        return du.DataLoader(self.to_dataset(), **kwargs)


class IdxDset[T](Dset[T], abc.ABC):
    """
    This is the type of `Dset` that is indexed.
    """

    @abc.abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abc.abstractmethod
    def __getitem__(self, index: int, /) -> typing.Any:
        raise NotImplementedError

    @abc.abstractmethod
    def __getitems__(self, index: IntArray, /) -> typing.Any:
        raise NotImplementedError

    @typing.override
    def to_dataset(self) -> du.Dataset[T]:
        return _IdxDataset(self)


class DatasetIdxDset[T](IdxDset[T]):
    """
    Adaptor from `du.Dataset` to `IdxDset`.
    """

    def __init__(self, dataset: du.Dataset[T], domain: Domain, collate_fn=None) -> None:
        self._dataset = dataset
        self._domain = domain
        self._colalte_fn = collate_fn

    @typing.no_type_check
    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx):
        return self._dataset[idx]

    @typing.no_type_check
    def __getitems__(self, idx):
        return self._dataset.__getitems__(idx)

    @typing.no_type_check
    def to_dataset(self):
        # This is not the type, but duck typing, should be OK.
        return self

    @property
    def __domain__(self) -> Domain:
        return self._domain

    @property
    def collate_fn(self):
        return self._colalte_fn

    @property
    def dataset(self) -> du.Dataset[T]:
        return self._dataset


class _IdxDataset(du.Dataset):
    def __init__(self, dset: IdxDset) -> None:
        super().__init__()

        if not isinstance(dset, IdxDset):
            raise TypeError(f"{type(dset)=} should be `IdxDset`.")

        self._dset = dset

    def __repr__(self) -> str:
        return f"IdxDataset({self.dset!r})"

    def __len__(self) -> int:
        return len(self.dset)

    def __getitem__(self, index):
        return self.dset[index]

    def __getitems__(self, index):
        return self.dset.__getitems__(np.asarray(index))

    @property
    def __domain__(self) -> Domain:
        return self.dset.__domain__

    @property
    def dset(self) -> IdxDset:
        return self._dset


class IterDset[T](Dset[T], abc.ABC):
    """
    This is the iterator version of `Dset`.
    """

    @abc.abstractmethod
    def __iter__(self) -> cabc.Iterator[T]:
        """
        The method that yields the data in a sequential manner.
        """

        raise NotImplementedError

    @typing.override
    def to_dataset(self):
        return _IterDataset(self)


class SinkDset[T](Dset[T], abc.ABC):
    "A `Dset` that can be written to, by batches (tensors / tensor containers)."

    @abc.abstractmethod
    def extend(self, batch, /) -> None:
        raise NotImplementedError


class _IterDataset(du.IterableDataset):
    def __init__(self, dset: IterDset) -> None:
        super().__init__()

        if not isinstance(dset, IterDset):
            raise TypeError(f"{type(dset)=} should be `IterDset`.")

        self._dset = dset

    def __repr__(self) -> str:
        return f"IterDataset({self.dset!r})"

    def __iter__(self):
        yield from self.dset

    @property
    def __domain__(self) -> Domain:
        return self.dset.__domain__

    @property
    def dset(self) -> IterDset:
        return self._dset
