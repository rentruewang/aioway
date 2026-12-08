# Copyright (c) AIoWay Authors - All Rights Reserved

"Domain are a set of common 'type's we support."

import abc
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway.t.attrs import InexactShape, Shape, ShapeGlob, WrongNdim
from aioway.t.cols import is_tensor_container, is_tensor_or_none_container
from aioway.t.overrides import has_real

from .extends import Refines, SearchExtends

__all__ = [
    "Domain",
    "InvalidValueForDomain",
    "NotNullDomain",
    "PureDomain",
    "KindDomain",
    "UnitDomain",
    "AnyDomain",
    "check_type_of",
    "check_data_of",
]


class InvalidValueForDomain(ValueError):
    """
    This error is raised if the value is not accepted.
    """


@typing.dataclass_transform(frozen_default=True, field_specifiers=(dcls.field,))
class _DomainDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True)(cls)


class Domain[T = typing.Any](SearchExtends, _DomainDclsMixin, abc.ABC):
    """
    The base type for `Domain`s.

    A `Domain` in `aioway` reprsents a batch of data,
    describing how it behaves and how we can interact with it.

    For instance, images, videos, texts, trees etc.
    """

    def __contains__(self, value: T) -> bool:
        try:
            self.check(value)
        except InvalidValueForDomain:
            return False
        else:
            return True

    @property
    def __domain_fields__(self) -> cabc.Mapping[str, typing.Any]:
        """
        The fields used for covariance comparison (type args).

        Default to dataclass fields.
        """

        return {f.name: getattr(self, f.name) for f in dcls.fields(self)}

    def _is_sub(self, domain: typing.Any, /) -> bool:
        "Strict sub domain. `AnyDomain` is the top, else structural."

        if isinstance(domain, AnyDomain):
            return True

        # If type is not equal, must be a super type.
        if type(self) is not type(domain):
            return any(base.is_sub(domain) for base in self._extends_bases())

        # Type is equal. E.g. `list[Image] <= list[Any]`.
        # Drop the container, compare if `Image <= Any`.
        # Same keys, every field is an `Extends`, compared with `is_sub`.
        ours = self.__domain_fields__
        theirs = domain.__domain_fields__

        if ours.keys() != theirs.keys():
            return False

        return all(val.is_sub(theirs[key]) for key, val in ours.items())

    @typing.override
    def _extends_bases(self) -> cabc.Sequence[Domain]:
        """
        The immediate base types that this base `Domain` extends.

        For example, an `Image` is a `Grid`.
        """

        return []

    @abc.abstractmethod
    def check(self, obj: T, /) -> None:
        """
        Check if `obj` is valid.

        Raises `InvalidValueForDomain` if not.
        """

        raise NotImplementedError


class NotNullDomain[T = typing.Any](Domain[T]):
    """
    Any non null value, i.e. a container whose leaves are tensors or `None` (from effects).
    """

    def __str__(self) -> str:
        return "NOT_NULL"

    def check(self, obj: T, /) -> None:
        if not is_tensor_or_none_container(obj):
            raise InvalidValueForDomain(
                f"Not a tensor or none container: {type(obj)=}."
            )

    @property
    def shape_glob(self) -> ShapeGlob:
        "The shape per example. Batch is any leading dims in front of it. Default `...`, any shape."

        return ShapeGlob()

    @property
    def shape(self) -> Shape:
        if (shape := self.shape_glob.exact_shape) is None:
            raise InexactShape(f"{self.shape_glob} is not exact")

        return shape

    @property
    def ndim(self) -> int:
        return self.shape_glob.ndim

    def batch_size_of(self, obj: typing.Any, /) -> Shape:
        """
        The leading dims of `obj.shape`, in front of the trailing ones `shape_glob` matches.

        `...` matches as few dims as possible, s.t. the batch is as big as possible.
        E.g. `shape_glob` `(..., 3)` on `(8, 4, 3)` -> `(8, 4)`, the default `(...,)` -> the whole shape.

        Raises:
            WrongNdim: If no trailing dims of `obj.shape` match `shape_glob`.
        """

        dims = tuple(obj.shape)
        glob = self.shape_glob

        # Item dims if `...` matches none.
        fewest = sum(d is not ... for d in glob.dims)

        # Attempt every sizes.
        for cut in range(len(dims) - fewest, -1, -1):
            if dims[cut:] in glob:
                return Shape.parse(dims[:cut])

        raise WrongNdim(f"No trailing dims of {list(dims)} match {glob}.")


class PureDomain[T = typing.Any](NotNullDomain[T]):
    """
    Any effect free value, i.e. a tensor container.
    The base of the data domains.
    """

    def __str__(self) -> str:
        return "PURE"

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return [NotNullDomain()]

    def check(self, obj: T, /) -> None:
        if not is_tensor_container(obj):
            raise InvalidValueForDomain(f"Not a tensor container: {type(obj)=}.")

        self.check_type(obj)

        if has_real(obj):
            self.check_data(obj)

    def check_type(self, obj: T, /) -> None:
        """
        Checks that can be run on fake values.
        """

    def check_data(self, obj: T, /) -> None:
        """
        Checks that should be run on real values.
        """


class KindDomain[T = typing.Any](PureDomain[T]):
    """
    The base of the 4 kinds: item, seq, set, tree. A kind only compares to its own class.
    Leading dims are batch: extra outer levels are peeled first, e.g. `grid(2, 3, 5).is_sub(grid(3, 5))`.
    """

    refine: Refines = dcls.field(default=Refines(), kw_only=True)
    "Value facts, e.g. `Refines.of(AudioRefine(sample_rate=16000))`."

    @property
    def shape_glob(self) -> ShapeGlob:
        "No list dims by default (item, struct, dict, tree). Seq / set add theirs."

        return ShapeGlob.empty()

    def _peel(self) -> KindDomain | None:
        "The level inside, if this level can leak into the batch (seq / set)."

        return None

    def _is_sub(self, domain: typing.Any, /) -> bool:
        if isinstance(domain, AnyDomain) or type(domain) in (PureDomain, NotNullDomain):
            return True

        if not isinstance(domain, KindDomain):
            return False

        ours: KindDomain | None = self
        while ours is not None and ours.ndim > domain.ndim:
            ours = ours._peel()

        return ours is not None and (ours == domain or Domain._is_sub(ours, domain))

    def check(self, obj: T, /) -> None:
        super().check(obj)
        self.refine.check_type(obj)

        if has_real(obj):
            self.refine.check_data(obj)


class UnitDomain(Domain[None]):
    """
    Only `None`. The domain of `EffectOp`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def check(self, obj: None, /) -> None:
        if obj is not None:
            raise InvalidValueForDomain(f"Expected None, got {type(obj)=}.")


# Some other domain implementations ====


class AnyDomain(Domain):
    """
    Accepts any value. The top of the `Domain` hierarchy.
    Either `NotNullDomain` or `UnitDomain`.
    """

    def __str__(self) -> str:
        return "ANY"

    def check(self, obj, /) -> None:
        if obj is None:
            return

        NotNullDomain().check(obj)


# Inner checks (an inner may be `AnyDomain`, which only has `check`) ====


def check_type_of(domain: Domain, obj, /) -> None:
    "`check_type` for a `PureDomain`, `check` otherwise (e.g. `AnyDomain`)."

    if isinstance(domain, PureDomain):
        domain.check_type(obj)
    else:
        domain.check(obj)

    if isinstance(domain, KindDomain):
        domain.refine.check_type(obj)


def check_data_of(domain: Domain, obj, /) -> None:
    "`check_data` for a `PureDomain`, nothing otherwise."

    if isinstance(domain, PureDomain):
        domain.check_data(obj)

    if isinstance(domain, KindDomain):
        domain.refine.check_data(obj)
