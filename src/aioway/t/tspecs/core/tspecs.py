# Copyright (c) AIoWay Authors - All Rights Reserved

"TSpec are a set of common 'type's we support."

import abc
import contextvars
import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

from aioway.t.attrs import InexactShape, Shape, ShapeGlob, WrongNdim
from aioway.t.cols import is_tensor_container, is_tensor_or_none_container
from aioway.t.overrides import has_real
lazy from aioway.t.faten import RouteFatenMode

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


class InvalidValueForTSpec(AssertionError):
    """
    Raised by `assert_is_in` if the value is not accepted. An `AssertionError`, like torchrl.
    """


_ROUTING = contextvars.ContextVar("_ROUTING", default=False)
"If `_fake_passes` already routes, nested `is_in`s run as is."


def _fake_passes[F: cabc.Callable](is_in: F, /) -> F:
    """
    On fake values, run `is_in` with data dependent ops routed (`RouteFatenMode`):
    value comparisons (`.item()` on bools) are `True`, shape / dtype logic runs as is.
    """

    @functools.wraps(is_in)
    def wrapper(self, obj, /):
        if _ROUTING.get() or has_real(obj):
            return is_in(self, obj)

        token = _ROUTING.set(True)
        try:
            with RouteFatenMode().activate():
                return bool(is_in(self, obj))
        finally:
            _ROUTING.reset(token)

    return typing.cast(F, wrapper)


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

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        # Every `is_in` is safe on fake values.
        if "is_in" in vars(cls):
            cls.is_in = _fake_passes(vars(cls)["is_in"])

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
        return self.is_in(value)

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
    def assert_is_in(self, obj: T, /) -> None:
        "Raises `InvalidValueForTSpec` (an `AssertionError`) if not `is_in`. Override `is_in`, not this."

        if not self.is_in(obj):
            raise InvalidValueForTSpec(f"{type(obj).__name__} is not in {self}")

    def is_in(self, obj: T, /) -> bool:
        """
        If `obj` is valid. Default: a tensor or none container.

        On fake values, value comparisons are `True` (see `_fake_passes`), shape / dtype are checked.
        """

        return obj is None or is_tensor_or_none_container(obj)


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

    def is_in(self, obj, /) -> bool:
        return is_tensor_container(obj)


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

    def is_in(self, obj: T, /) -> bool:
        return super().is_in(obj) and self.refine.is_in(obj)


class UnitTSpec(TSpec[None]):
    """
    Only `None`. The tspec of effect `Thunk`s, which only have effects.
    """

    def __str__(self) -> str:
        return "UNIT"

    def is_in(self, obj: None, /) -> bool:
        return obj is None


# Some other tspec implementations ====


class AnyTSpec(TSpec):
    """
    Accepts any value. The top of the `TSpec` hierarchy.
    """

    def __str__(self) -> str:
        return "ANY"


def _flatten(cls: type[AndTSpec | OrTSpec], tspec: typing.Any) -> tuple[TSpec, ...]:
    "`(a & b) & c` -> parts `(a, b, c)`, same for `|`, at any depth."

    if type(tspec) is not cls:
        assert isinstance(tspec, TSpec)
        return (tspec,)

    return tuple(part for d in tspec.tspecs for part in _flatten(cls, d))
