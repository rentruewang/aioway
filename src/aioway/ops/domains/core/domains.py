# Copyright (c) AIoWay Authors - All Rights Reserved

"Domain are a set of common 'type's we support."

import abc
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway.t import (
    InexactShape,
    Shape,
    ShapeGlob,
    WrongNdim,
    has_real,
    is_tensor_container,
    is_tensor_or_none_container,
)

from .extends import Extends, Refines, SearchExtends
lazy from .logics import AndDomain, NotDomain, OrDomain

__all__ = [
    "Domain",
    "InvalidValueForDomain",
    "NotNullDomain",
    "SearchMixin",
    "ShapeMixin",
    "KindDomain",
    "UnitDomain",
    "AnyDomain",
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


class Domain[T = typing.Any](Extends, _DomainDclsMixin, abc.ABC):
    """
    The base type for `Domain`s.

    A `Domain` in `aioway` reprsents a batch of data,
    describing how it behaves and how we can interact with it.

    For instance, images, videos, texts, trees etc.
    """

    def __and__(self, other: Domain, /) -> Domain:
        "Valid for both, see `AndDomain`."

        return AndDomain(_flatten(AndDomain, self) + _flatten(AndDomain, other))

    def __or__(self, other: Domain, /) -> Domain:
        "Valid for either, see `OrDomain`."

        return OrDomain(_flatten(OrDomain, self) + _flatten(OrDomain, other))

    def __invert__(self) -> Domain:
        "Valid if this rejects it, see `NotDomain`."

        return NotDomain(self)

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
        "Strict sub domain. Default: only under `AnyDomain`, the top."

        return isinstance(domain, AnyDomain)

    @typing.final
    def check(self, obj: T, /) -> None:
        """
        Check if `obj` is valid: `check_type`, then `check_data` if `obj` has real values.

        Raises `InvalidValueForDomain` if not. Override `check_type` / `check_data`, not this.
        """

        self.check_type(obj)

        if has_real(obj):
            self.check_data(obj)

    def check_type(self, obj: T, /) -> None:
        """
        Checks that can be run on fake values. Default: a tensor or none container.
        """

        if obj is not None and not is_tensor_or_none_container(obj):
            raise InvalidValueForDomain(
                f"Not a tensor or none container: {type(obj)=}."
            )

    def check_data(self, obj: T, /) -> None:
        """
        Checks that should be run on real values.
        """


class SearchMixin(SearchExtends):
    """
    Covariance for the purer domains, whose fields are all `Extends`.
    Same type: compared field by field. Else: under one of `_extends_bases()`, or `Domain`'s default.

    Put it before `Domain` in the bases.
    """

    def _is_sub(self, domain: typing.Any, /) -> bool:
        # If type is not equal, must be a super type.
        if type(self) is not type(domain):
            return super()._is_sub(domain)

        # Type is equal. E.g. `list[Image] <= list[Any]`.
        # Drop the container, compare if `Image <= Any`.
        # Same keys, every field is an `Extends`, compared with `is_sub`.
        assert isinstance(self, Domain), "Mix into a `Domain`."
        ours = self.__domain_fields__
        theirs = domain.__domain_fields__

        if ours.keys() != theirs.keys():
            return False

        return all(val.is_sub(theirs[key]) for key, val in ours.items())

    @typing.override
    def _extends_bases(self) -> cabc.Sequence[Domain]:
        """
        The immediate base types that this `Domain` extends.

        For example, an `Image` is a `Grid`.
        """

        return []


class ShapeMixin:
    "Shape related methods of a `Domain`, for tensor containers. E.g. `UnitDomain` has no shape."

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


class NotNullDomain(ShapeMixin, Domain):
    "Any tensor container (no `None`s)."

    def __str__(self) -> str:
        return "NOT_NULL"

    def check_type(self, obj, /) -> None:
        _check_tensors(obj)


class KindDomain[T = typing.Any](SearchMixin, ShapeMixin, Domain[T]):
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

    def check_type(self, obj: T, /) -> None:
        _check_tensors(obj)

    def _peel(self) -> KindDomain | None:
        "The level inside, if this level can leak into the batch (seq / set)."

        return None

    def _is_sub(self, domain: typing.Any, /) -> bool:
        if isinstance(domain, AnyDomain) or type(domain) is NotNullDomain:
            return True

        if not isinstance(domain, KindDomain):
            return False

        # Don't compare the first few dimensions.
        # It's treated as batch in this check.
        ours: KindDomain | None = self
        while ours is not None and ours.ndim > domain.ndim:
            ours = ours._peel()

        # Fewer dims, cannot be sub.
        if ours is None:
            return False

        # More dims, compare inner / fields.
        return ours == domain or super()._is_sub(domain)

    def check_type(self, obj: T, /) -> None:
        super().check_type(obj)
        self.refine.check_type(obj)

    def check_data(self, obj: T, /) -> None:
        super().check_data(obj)
        self.refine.check_data(obj)


class UnitDomain(Domain[None]):
    """
    Only `None`. The domain of effect `Op`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def check_type(self, obj: None, /) -> None:
        if obj is not None:
            raise InvalidValueForDomain(f"Expected None, got {type(obj)=}.")


# Some other domain implementations ====


class AnyDomain(Domain):
    """
    Accepts any value. The top of the `Domain` hierarchy.
    """

    def __str__(self) -> str:
        return "ANY"


def _check_tensors(obj: typing.Any) -> None:
    if not is_tensor_container(obj):
        raise InvalidValueForDomain(f"Not a tensor container: {type(obj)=}.")


def _flatten(cls: type[AndDomain | OrDomain], domain: typing.Any) -> tuple[Domain, ...]:
    "`(a & b) & c` -> parts `(a, b, c)`, same for `|`, at any depth."

    if type(domain) is not cls:
        assert isinstance(domain, Domain)
        return (domain,)

    return tuple(part for d in domain.domains for part in _flatten(cls, d))
