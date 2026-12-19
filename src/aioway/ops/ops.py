# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

import torch

from aioway._pytrees import tree_flatten, tree_leaves, tree_map_only
from aioway._utils import LazyKey, UnhashableKey
from aioway.t import TSpec, is_tensor_container

lazy from .execs import executor

__all__ = [
    "Thunk",
    "is_effect",
    "OpTSpecMismatch",
    "OpReplacer",
    "strict_tspec_mode",
    "strict_tspec_inference",
    "check_sub",
]


class OpTSpecMismatch(ValueError):
    "The exception is raised by `__tspec__` to signal `Thunk` is invalid."


_strict_mode = False
"Strict: a dep must be a sub tspec. Loose: anything else is checked on run time."


def strict_tspec_mode() -> bool:
    "Whether the tspec inference is strict, see `_strict_mode`."

    return _strict_mode


@ctxl.contextmanager
def strict_tspec_inference(strict: bool = True) -> cabc.Generator[None]:
    "Temporarily set the strict mode of the tspec checks."

    global _strict_mode

    before, _strict_mode = _strict_mode, strict
    try:
        yield
    finally:
        _strict_mode = before


@typing.dataclass_transform(eq_default=False, field_specifiers=(dcls.field,))
class _ThunkDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(eq=False)(cls)


class Thunk[T = typing.Any](_ThunkDclsMixin, abc.ABC):
    """
    The base class for expressions.

    Opessions refer to those operations that are

    1. Pure.
    2. Operate on batches.

    It can be converted into an `nn.Module` easily.
    """

    __match_args__: typing.ClassVar[tuple[str, ...]]

    __strict_tspec__: bool = dcls.field(
        default_factory=strict_tspec_mode, init=False, compare=False, repr=False
    )
    "Whether built in strict mode, s.t. the static check holds regardless of the mode on run time."

    def __post_init__(self) -> None:
        # Instantiate the tspec, also performs checks.
        _ = self.__tspec__

    def __call__(self) -> T:

        return executor()(self)

    def __eq__(self, other: typing.Any) -> bool:
        "Compare to the other using `Thunk`'s specific keys."
        if not isinstance(other, Thunk):
            return NotImplemented

        return self.key() == other.key()

    def __hash__(self) -> int:
        "Use the key in op for comparison + the types."
        return hash(self.key())

    @functools.cached_property
    def __tspec__(self) -> TSpec:
        self._static_check_tspec()
        return self._infer_tspec()

    @property
    @abc.abstractmethod
    def __required_tspecs__(self) -> cabc.Sequence[TSpec]:
        """
        The tspecs required of `__deps__`, the same length and order.
        """

        raise NotImplementedError

    @property
    def __deps__(self) -> tuple[Thunk, ...]:
        """
        The `Thunk`s that this current expression depends on, in field order, may repeat.
        This is found automatically by default.
        """

        def gen():
            for fo in _field_ops(self):
                yield from fo.ops

        return tuple(gen())

    @typing.final
    def __order__(self) -> tuple[tuple[Thunk, Thunk], ...]:
        """
        Extra run order between `__deps__`, as `(before, after)` edges.
        `NotImplemented` if pure (no order). `()` for effect op that does not have deps.
        """

        # No order, pure.
        if (order := self._effect_order()) is NotImplemented:
            return NotImplemented

        deps = set(self.__deps__)
        for edge in order:
            if not all(op in deps for op in edge):
                raise OpTSpecMismatch(f"order edge not in deps: {edge}")
        return order

    @functools.cached_property
    @typing.final
    def __pure__(self) -> bool:
        "No order (effect) here, and all deps are pure."

        return not is_effect(self) and all(dep.__pure__ for dep in self.__deps__)

    def _static_check_tspec(self) -> None:
        """
        Check the tspecs of `__deps__` against `__required_tspecs__`.

        See `check_sub`.
        """

        deps, required = self.__deps__, self.__required_tspecs__

        if len(deps) != len(required):
            raise OpTSpecMismatch(f"{len(deps)=} != {len(required)=}")

        for dep, req in zip(deps, required):
            check_sub(dep.__tspec__, req, self.__strict_tspec__)

    @abc.abstractmethod
    def _infer_tspec(self) -> TSpec:
        """
        The output tspec, given that `_static_check_tspec` passed.
        """

        raise NotImplementedError

    def _effect_order(self) -> tuple[tuple[Thunk, Thunk], ...]:
        "Override to make this an effect. `()` is an effect with no order. Default `NotImplemented`, pure."

        return NotImplemented

    @abc.abstractmethod
    def execute(self) -> T:
        """
        Evaluate and compute the result of this expression.
        """

        raise NotImplementedError

    @property
    def content(self) -> LazyKey:
        "`key` of this node only, nested `Thunk`s masked."

        return self.key(shallow=True)

    def key(self, shallow: bool = False) -> LazyKey:
        "The keys used for comparisons, lazy. `shallow` masks nested `Thunk`s with `NotImplemented`."

        return LazyKey(self._key(shallow))

    def _key(self, shallow: bool):
        # `type` first because it's cheap. Tensors by identity.
        yield type(self)

        fields = [getattr(self, f.name) for f in dcls.fields(self) if f.compare]

        # If shallow, remove children `Thunk`s by replacing them with `NotImplemented`
        if shallow:
            is_op = lambda obj: isinstance(obj, Thunk)
            fields = tree_map_only(
                Thunk, lambda _: NotImplemented, fields, is_leaf=is_op
            )

        leaves, spec = tree_flatten(fields)
        yield spec
        yield from map(_leaf_key, leaves)

    def replace(self, replacement: cabc.Mapping[Thunk, Thunk], /) -> Thunk:
        return OpReplacer(mapping=replacement)(self)

    def post_order(self) -> cabc.Iterator[Thunk]:
        """
        Get the post order traversal of `Thunk`, each `Thunk` yielded once (by equality).

        Deps come before their consumers; shared sub graphs are not revisited.
        """

        seen: set[Thunk] = set()

        def visit(node: Thunk) -> cabc.Iterator[Thunk]:
            if node in seen:
                return

            seen.add(node)

            for dep in node.__deps__:
                yield from visit(dep)

            yield node

        yield from visit(self)


def is_effect(op: Thunk) -> bool:
    "`op` itself is an effect (defines an `__order__`), not just downstream of one."

    return op.__order__() is not NotImplemented


@dcls.dataclass(frozen=True)
class OpReplacer:
    """
    Replaces the `Thunk`s in `mapping`.

    Only `Thunk`s depending on a replaced `Thunk` are rebuilt (with `dcls.replace`),
    the rest are kept as is. Each `Thunk` is visited at most once.
    """

    mapping: cabc.Mapping[Thunk, Thunk]
    "The `Thunk`s to replace, and their replacements."

    seen: dict[Thunk, Thunk] = dcls.field(default_factory=dict)
    "The result for each `Thunk` visited so far."

    def __call__(self, op: Thunk) -> Thunk:
        if op not in self.seen:
            self.seen[op] = self._maybe_replace(op)

        return self.seen[op]

    def _maybe_replace(self, op: Thunk) -> Thunk:
        if op in self.mapping:
            return self.mapping[op]

        changes: dict[str, typing.Any] = {}
        for old in _field_ops(op):
            # Convert also nested `Thunk`s in containers.
            new = _FieldOps(old.name, tree_map_only(Thunk, self, old.value))

            # Replacement has happened.
            olds, news = old.ops, new.ops
            if len(olds) != len(news) or any(o is not n for o, n in zip(olds, news)):
                changes[new.name] = new.value

        # All children unchanged, and `op` itself is not replaced.
        if not changes:
            return op

        return dcls.replace(op, **changes)


@dcls.dataclass(frozen=True)
class _FieldOps:
    name: str
    "The field name."

    value: typing.Any
    "The field value."

    @property
    def ops(self) -> list[Thunk]:
        "The `Thunk`s nested in `value`, found by pytree."

        def leaves():
            is_op = lambda f: isinstance(f, Thunk)
            for leaf in tree_leaves(self.value, is_leaf=is_op):
                if isinstance(leaf, Thunk):
                    yield leaf

        return list(leaves())


def _leaf_key(leaf: typing.Any) -> typing.Any:
    if isinstance(leaf, torch.Tensor):
        return UnhashableKey(leaf)

    if is_tensor_container(leaf):
        raise TypeError(f"Tensor container should be decomposed: {type(leaf)}")

    return leaf


def _field_ops(op: Thunk) -> cabc.Iterator[_FieldOps]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldOps(field.name, value)


def check_sub(actual: TSpec, required: TSpec, strict: bool) -> bool:
    """
    Statically check `actual` against `required`.

    Returns:
        `True` if a sub tspec, `False` if not (loose only, checked on run time).

    Raises:
        OpTSpecMismatch: if not a sub tspec in strict mode.
    """

    if actual.is_sub(required):
        return True

    if strict:
        raise OpTSpecMismatch(f"expected {required}, got {actual}")

    return False
