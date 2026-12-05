# Copyright (c) AIoWay Authors - All Rights Reserved

"""
Domains of tensors whose dimensions are tagged: lists, batches, temporal, spatial.

Lists check dimensions from the right: a list `ndim` deep checks dimension `-ndim`.
An image is `List[Spatial[Spatial]]`, `[C, H, W]`.
Batch is implicit: any leading dimensions in front of the ones a domain describes.
"""

import abc
import dataclasses as dcls
import enum
from collections import abc as cabc

import torch

from aioway.t.attrs import DTypeFamily, Shape, parse_attr

from .domains import Extends, InvalidValueForDomain, NotNullDomain

__all__ = [
    "TensorDomain",
    "TensorItemDomain",
    "DTypeFamilyMixin",
    "RequiresGradMixin",
    "RangeMixin",
    "IntTensorDomain",
    "FloatTensorDomain",
    "ScoreTensorDomain",
    "IntItemDomain",
    "IntRangeItemDomain",
    "SizedMixin",
    "AxisOrdering",
    "ListDomain",
    "TensorListDomain",
    "SizedListDomain",
    "WaveDomain",
    "SpectrogramDomain",
]


# Tensors ====


class TensorDomain(NotNullDomain[torch.Tensor]):
    "Any tensor."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [NotNullDomain()]

    def check_type(self, obj: torch.Tensor, /) -> None:
        if not isinstance(obj, torch.Tensor):
            raise InvalidValueForDomain(f"Expected a tensor, got {type(obj)=}.")


class SizedMixin(TensorDomain, abc.ABC):
    """
    A tensor domain with a known `shape` per example.

    Batch is not part of `shape`: any leading dimensions in front of it.
    """

    @property
    @abc.abstractmethod
    def shape(self) -> Shape:
        raise NotImplementedError

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def batch_size_of(self, obj: torch.Tensor, /) -> Shape:
        "The leading dimensions of `obj`, in front of the ones `shape` describes."

        shape = parse_attr(obj).shape
        if len(shape) < self.ndim:
            raise InvalidValueForDomain(f"needs {self.ndim} dims, got {shape=}")

        return Shape.parse(list(shape)[: len(shape) - self.ndim])


class TensorItemDomain(SizedMixin):
    "A 0D tensor per example, where sized lists end."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorDomain()]

    @property
    def shape(self) -> Shape:
        return Shape.parse([])


# Tensor mixins ====


class DTypeFamilyMixin(TensorDomain):
    "A tensor of this dtype family."

    family: DTypeFamily = dcls.field(kw_only=True)
    "The dtype family the tensor must be in."

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        if (family := parse_attr(obj).dtype.family) != self.family:
            raise InvalidValueForDomain(
                f"dtype family {family}, expected {self.family}"
            )


class RequiresGradMixin(TensorDomain):
    "A tensor that requires grad or not."

    requires_grad: bool = dcls.field(kw_only=True)
    "Whether the tensor must require grad."

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        if (req_grad := parse_attr(obj).requires_grad) != self.requires_grad:
            raise InvalidValueForDomain(f"{req_grad=}, expected {self.requires_grad}")


class RangeMixin(TensorDomain):
    "A tensor whose values are in `[low, high]`."

    low: float = dcls.field(kw_only=True)
    "The smallest value allowed, inclusive."

    high: float = dcls.field(kw_only=True)
    "The largest value allowed, inclusive."

    def check_data(self, obj: torch.Tensor, /) -> None:
        super().check_data(obj)

        if not ((obj >= self.low) & (obj <= self.high)).all():
            raise InvalidValueForDomain(f"values not in [{self.low}, {self.high}]")


# Dtypes ====


class IntTensorDomain(DTypeFamilyMixin):
    "An int tensor."

    family: DTypeFamily = dcls.field(default="int", init=False)
    "Always int."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorDomain()]


class FloatTensorDomain(DTypeFamilyMixin):
    "A float tensor."

    family: DTypeFamily = dcls.field(default="float", init=False)
    "Always float."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorDomain()]


class ScoreTensorDomain(FloatTensorDomain, TensorItemDomain):
    "A float item per example, e.g. a loss."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [FloatTensorDomain(), TensorItemDomain()]


class IntItemDomain(DTypeFamilyMixin, TensorItemDomain):
    "One int per example."

    family: DTypeFamily = dcls.field(default="int", init=False)
    "Always int."


class IntRangeItemDomain(RangeMixin, IntItemDomain):
    "One int per example, values in `[low, high]`, e.g. a class id."


# Lists ====


class AxisOrdering(Extends, enum.Enum):
    """
    The flag to show what type of ordering this axis has.
    If fields are needed in the future,
    refactor this field (enum) into subclasses of listdomains.
    """

    RANDOM = "random"
    "No relation."

    TEMPORAL = "temporal"
    "Locality and causality, e.g. time."

    SPATIAL = "spatial"
    "Locality but no causality, e.g. image height / width, frequency bins."

    DISTRIBUTION = "distribution"
    "Sums to 1."

    @property
    def __extends__(self) -> cabc.Sequence[AxisOrdering]:
        # Any ordering is under `RANDOM`.
        return [] if self is AxisOrdering.RANDOM else [AxisOrdering.RANDOM]


class ListDomain(NotNullDomain):
    """
    A mixin for `inner` values in order, contiguous or not.
    """

    inner: NotNullDomain = NotNullDomain()
    "The type for the elements."

    ordering: AxisOrdering = AxisOrdering.RANDOM
    "The ordering of this axis."


class TensorListDomain(ListDomain, SizedMixin):
    """
    `TensorListDomain` mainly serves as a marker for a dimension of a tensor.

    `inner` values in order, `[L, ...]`.
    """

    inner: SizedMixin = TensorItemDomain()
    "Tensor lists nest sized domains, ending with an item."

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorDomain()]

    @property
    def shape(self) -> Shape:
        return Shape.parse([-1, *self.inner.shape])

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        shape = parse_attr(obj).shape
        if len(shape) < self.ndim:
            raise InvalidValueForDomain(f"needs {self.ndim} dims, got {shape=}")

        # Removing this list's dimension keeps the batch in front for `inner`.
        if shape[-self.ndim]:
            self.inner.check_type(obj.select(-self.ndim, 0))

    def check_data(self, obj: torch.Tensor, /) -> None:
        super().check_data(obj)

        # Data checks are on values, which do not change when a dimension is peeled.
        self.inner.check_data(obj)


# Sized lists ====


class SizedListDomain(TensorListDomain):
    "A list of this length, `-1` for any length."

    length: int = dcls.field(kw_only=True)
    "The length of the list."

    def __str__(self) -> str:
        return str(self.inner) + f"[{self.length}]"

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorListDomain(self.inner, self.ordering)]

    @property
    def shape(self) -> Shape:
        return Shape.parse([self.length, *self.inner.shape])

    def check_type(self, obj: torch.Tensor, /) -> None:
        super().check_type(obj)

        length = parse_attr(obj).shape[-self.ndim]
        if self.length != -1 and length != self.length:
            raise InvalidValueForDomain(f"length {length}, expected {self.length}")


# Waves ====


class WaveDomain(DTypeFamilyMixin, TensorListDomain):
    "Mono audio, `Temporal[float]`, `[S]`, sampled at `sample_rate` Hz."

    family: DTypeFamily = dcls.field(default="float", init=False)
    "Always float."

    ordering: AxisOrdering = dcls.field(default=AxisOrdering.TEMPORAL, init=False)
    "Always temporal."

    sample_rate: int = dcls.field(kw_only=True)
    "Samples per second. Waves of different rates are different domains."

    def __str__(self) -> str:
        return f"Wave[{self.sample_rate}]"

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [TensorListDomain(self.inner, AxisOrdering.TEMPORAL)]


class SpectrogramDomain(DTypeFamilyMixin, SizedListDomain):
    "Real spectrogram, `Spatial[Temporal[float]]`, `[bins, frames]`, e.g. magnitude or log-mel."

    family: DTypeFamily = dcls.field(default="float", init=False)
    "Always float, complex later."

    inner: SizedMixin = dcls.field(
        default=TensorListDomain(ordering=AxisOrdering.TEMPORAL), init=False
    )
    "Frames."

    ordering: AxisOrdering = dcls.field(default=AxisOrdering.SPATIAL, init=False)
    "Frequency bins, spatial."

    sample_rate: int = dcls.field(kw_only=True)
    "Of the source wave."

    def __str__(self) -> str:
        return f"Spectrogram[{self.length}, {self.sample_rate}]"

    @property
    def __extends__(self) -> cabc.Sequence[NotNullDomain]:
        return [SizedListDomain(self.inner, self.ordering, length=self.length)]
