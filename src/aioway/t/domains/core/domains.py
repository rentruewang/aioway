# Copyright (c) AIoWay Authors - All Rights Reserved

"Domain are a set of common 'type's we support."

import abc
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway.t.attrs import InexactShape, Shape, ShapeGlob, WrongNdim
from aioway.t.cols import is_tensor_container, is_tensor_or_none_container
from aioway.t.overrides import has_real

from ..extends import Extends, Refine, SearchExtends, TypeWrap

__all__ = [
    "Extends",
    "SearchExtends",
    "TypeWrap",
    "Domain",
    "InvalidValueForDomain",
    "NotNullDomain",
    "PureDomain",
    "KindDomain",
    "UnitDomain",
    "AnyDomain",
    "JointDomain",
    "TupleDomain",
    "PureTupleDomain",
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

    def is_sub(self, domain: Domain, /) -> bool:
        "Is `self` a sub domain of `domain` (or equal)."

        return self == domain or isinstance(domain, AnyDomain) or self._is_sub(domain)

    def _is_sub(self, domain: Domain[T], /) -> bool:
        "`is_sub` after the shared checks (equal, `AnyDomain`). Default: structural."

        # If type is not equal, must be a super type.
        if type(self) is not type(domain):
            return any(base.is_sub(domain) for base in self._extends_bases())

        # Type is equal. E.g. `list[Image] <= list[Any]`.
        # Drop the container, compare if `Image <= Any`.
        # Same keys, `Extends` fields covariant, other fields equal.
        ours = self.__domain_fields__
        theirs = domain.__domain_fields__

        if ours.keys() != theirs.keys():
            return False

        return all(_field_is_covariant(val, theirs[key]) for key, val in ours.items())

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
    The base of the 4 families: item, seq, set, tree.

    `is_sub` only compares within a family, after peeling leaked levels:
    leading dims are batch, so shapes compare from the end.
    E.g. `grid(2, 3, 5).is_sub(grid(3, 5))`.
    """

    kind: typing.ClassVar[str]
    "The family: 'item', 'seq', 'set' or 'tree'."

    refine: Refine | None = dcls.field(default=None, kw_only=True)
    "Value facts, e.g. `AudioRefine(sample_rate=16000)`. No subclass needed."

    @property
    def shape_glob(self) -> ShapeGlob:
        "No list dims by default (item, struct, dict, tree). Seq / set add theirs."

        return ShapeGlob.empty()

    def _peel(self) -> KindDomain | None:
        "The level inside, if this level can leak into the batch (seq / set)."

        return None

    def _is_sub(self, domain: Domain, /) -> bool:
        if type(domain) in (PureDomain, NotNullDomain):
            return True

        if not isinstance(domain, KindDomain):
            return False

        # Extra outer levels of `self` are batch: peel them.
        ours: KindDomain | None = self
        while ours is not None and ours.ndim > domain.ndim:
            ours = ours._peel()

        if ours is None or ours.kind != domain.kind:
            return False

        if domain.refine is not None and (
            ours.refine is None or not ours.refine.is_sub(domain.refine)
        ):
            return False

        return ours == domain or ours._is_sub_same_family(domain)

    def _is_sub_same_family(self, domain: KindDomain, /) -> bool:
        "Same family, same depth. Default: structural (`Domain._is_sub`)."

        return Domain._is_sub(self, domain)


class UnitDomain(Domain[None]):
    """
    Only `None`. The domain of `EffectOp`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def check(self, obj: None, /) -> None:
        if obj is not None:
            raise InvalidValueForDomain(f"Expected None, got {type(obj)=}.")


# Util function ====


def _field_is_covariant(ours, theirs) -> bool:
    """
    `Extends` fields (e.g. `Domain`s) must be under theirs, other fields must be equal.
    """

    if isinstance(ours, Extends) != isinstance(theirs, Extends):
        raise AssertionError(f"Both must be extends or both not be. {ours=}, {theirs=}")

    if isinstance(ours, Extends):
        return ours.is_sub(theirs)

    # For normal field, they must be equal.
    return ours == theirs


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


class TupleDomain(NotNullDomain[tuple]):
    """
    A fixed length tuple, each item in its own domain (may be `UnitDomain`).
    E.g. the output of `GatherOp`.
    """

    domains: tuple[Domain, ...]
    "The domain of each item."

    def __str__(self) -> str:
        return "(" + ", ".join(str(d) for d in self.domains) + ")"

    def check(self, obj, /) -> None:
        super().check(obj)
        self._check_items(obj)

    def _check_items(self, obj, /) -> None:
        if not isinstance(obj, tuple) or len(obj) != len(self.domains):
            raise InvalidValueForDomain(
                f"Expected a tuple of {len(self.domains)}, got {type(obj)=}."
            )

        for domain, item in zip(self.domains, obj):
            domain.check(item)


class PureTupleDomain(PureDomain[tuple], TupleDomain):
    """
    A `TupleDomain` whose items are all `PureDomain`s, i.e. no effects.
    """

    domains: tuple[PureDomain, ...]
    "The domain of each item."

    def __post_init__(self) -> None:
        if not all(isinstance(d, PureDomain) for d in self.domains):
            raise ValueError(f"Items must be `PureDomain`s. Got {self.domains=}.")

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return [TupleDomain(self.domains), PureDomain()]

    def __str__(self) -> str:
        return TupleDomain.__str__(self)

    def check_type(self, obj, /) -> None:
        self._check_items(obj)


class JointDomain(PureDomain):
    """
    Accepts any of those domain that is valid.
    """

    domains: tuple[Domain, ...]
    "The domains that this `JointDomain` can take."

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return list(self.domains)

    def __str__(self) -> str:
        return " | ".join(str(d) for d in self.domains)

    def check_type(self, obj):
        invoke = lambda d: d.check_type(obj)
        self._check(invoke)

    def check_data(self, obj):
        invoke = lambda d: d.check_data(obj)
        self._check(invoke)

    def _check(self, invoke: cabc.Callable[[Domain], None]) -> None:
        for domain in self.domains:
            try:
                invoke(domain)
            except InvalidValueForDomain:
                continue
            else:
                return

        raise InvalidValueForDomain(self)


# Inner checks (an inner may be `AnyDomain`, which only has `check`) ====


def check_type_of(domain: Domain, obj, /) -> None:
    "`check_type` for a `PureDomain`, `check` otherwise (e.g. `AnyDomain`)."

    if isinstance(domain, PureDomain):
        domain.check_type(obj)
    else:
        domain.check(obj)


def check_data_of(domain: Domain, obj, /) -> None:
    "`check_data` for a `PureDomain`, nothing otherwise."

    if isinstance(domain, PureDomain):
        domain.check_data(obj)
