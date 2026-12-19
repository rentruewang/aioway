# Copyright (c) AIoWay Authors - All Rights Reserved

"TSpec are a set of common 'type's we support."

import abc
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway.t.attrs import InexactShape, Shape, ShapeGlob, WrongNdim
from aioway.t.cols import is_tensor_container, is_tensor_or_none_container
from aioway.t.overrides import has_real

from .extends import ComposedSearchExtends, Extends, Refines
lazy from .logics import AndTSpec, NotTSpec, OrTSpec

__all__ = [
    "TSpec",
    "InvalidValueForTSpec",
    "NotNullTSpec",
    "ShapeMixin",
    "KindTSpec",
    "UnitTSpec",
    "AnyTSpec",
]


class InvalidValueForTSpec(ValueError):
    """
    This error is raised if the value is not accepted.
    """


@typing.dataclass_transform(frozen_default=True, field_specifiers=(dcls.field,))
class _TSpecDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True)(cls)


class TSpec[T = typing.Any](Extends, _TSpecDclsMixin, abc.ABC):
    """
    The base type for `TSpec`s.

    A `TSpec` in `aioway` reprsents a batch of data,
    describing how it behaves and how we can interact with it.

    For instance, images, videos, texts, trees etc.
    """

    def __and__(self, other: TSpec, /) -> TSpec:
        "Valid for both, see `AndTSpec`."

        return AndTSpec(_flatten(AndTSpec, self) + _flatten(AndTSpec, other))

    def __or__(self, other: TSpec, /) -> TSpec:
        "Valid for either, see `OrTSpec`."

        return OrTSpec(_flatten(OrTSpec, self) + _flatten(OrTSpec, other))

    def __invert__(self) -> TSpec:
        "Valid if this rejects it, see `NotTSpec`."

        return NotTSpec(self)

    def __contains__(self, value: T) -> bool:
        try:
            self.check(value)
        except InvalidValueForTSpec:
            return False
        else:
            return True

    @property
    def __tspec_fields__(self) -> cabc.Mapping[str, typing.Any]:
        """
        The fields used for covariance comparison (type args).

        Default to dataclass fields.
        """

        return {f.name: getattr(self, f.name) for f in dcls.fields(self)}

    def _is_sub(self, tspec: typing.Any, /) -> bool:
        "Strict sub tspec. Default: only under `AnyTSpec`, the top."

        return isinstance(tspec, AnyTSpec)

    @typing.final
    def check(self, obj: T, /) -> None:
        """
        Check if `obj` is valid: `check_type`, then `check_data` if `obj` has real values.

        Raises `InvalidValueForTSpec` if not. Override `check_type` / `check_data`, not this.
        """

        self.check_type(obj)

        if has_real(obj):
            self.check_data(obj)

    def check_type(self, obj: T, /) -> None:
        """
        Checks that can be run on fake values. Default: a tensor or none container.
        """

        if obj is not None and not is_tensor_or_none_container(obj):
            raise InvalidValueForTSpec(
                f"Not a tensor or none container: {type(obj)=}."
            )

    def check_data(self, obj: T, /) -> None:
        """
        Checks that should be run on real values.
        """


class ShapeMixin:
    "Shape related methods of a `TSpec`, for tensor containers. E.g. `UnitTSpec` has no shape."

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


class NotNullTSpec(ShapeMixin, TSpec):
    "Any tensor container (no `None`s)."

    def __str__(self) -> str:
        return "NOT_NULL"

    def check_type(self, obj, /) -> None:
        _check_tensors(obj)


class KindTSpec[T = typing.Any](ComposedSearchExtends, ShapeMixin, TSpec[T]):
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

    def _peel(self) -> KindTSpec | None:
        "The level inside, if this level can leak into the batch (seq / set)."

        return None

    def _is_sub(self, tspec: typing.Any, /) -> bool:
        if isinstance(tspec, AnyTSpec) or type(tspec) is NotNullTSpec:
            return True

        if not isinstance(tspec, KindTSpec):
            return False

        # Don't compare the first few dimensions.
        # It's treated as batch in this check.
        ours: KindTSpec | None = self
        while ours is not None and ours.ndim > tspec.ndim:
            ours = ours._peel()

        # Fewer dims, cannot be sub.
        if ours is None:
            return False

        # More dims, compare inner / fields.
        return ours == tspec or super()._is_sub(tspec)

    def check_type(self, obj: T, /) -> None:
        super().check_type(obj)
        self.refine.check_type(obj)

    def check_data(self, obj: T, /) -> None:
        super().check_data(obj)
        self.refine.check_data(obj)


class UnitTSpec(TSpec[None]):
    """
    Only `None`. The tspec of effect `Op`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def check_type(self, obj: None, /) -> None:
        if obj is not None:
            raise InvalidValueForTSpec(f"Expected None, got {type(obj)=}.")


# Some other tspec implementations ====


class AnyTSpec(TSpec):
    """
    Accepts any value. The top of the `TSpec` hierarchy.
    """

    def __str__(self) -> str:
        return "ANY"


def _check_tensors(obj: typing.Any) -> None:
    if not is_tensor_container(obj):
        raise InvalidValueForTSpec(f"Not a tensor container: {type(obj)=}.")


def _flatten(cls: type[AndTSpec | OrTSpec], tspec: typing.Any) -> tuple[TSpec, ...]:
    "`(a & b) & c` -> parts `(a, b, c)`, same for `|`, at any depth."

    if type(tspec) is not cls:
        assert isinstance(tspec, TSpec)
        return (tspec,)

    return tuple(part for d in tspec.tspecs for part in _flatten(cls, d))
