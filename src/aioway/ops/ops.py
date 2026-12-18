# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

import torch

from aioway._pytrees import tree_flatten, tree_leaves, tree_map_only
from aioway._utils import UnhashableKey
from aioway.t import Domain, is_tensor_container

lazy from .execs import executor

__all__ = [
    "Op",
    "is_effect",
    "OpDomainMismatch",
    "OpReplacer",
    "strict_domain_mode",
    "strict_domain_inference",
    "check_sub",
]


class OpDomainMismatch(ValueError):
    "The exception is raised by `__domain__` to signal `Op` is invalid."


_strict_mode = False
"Strict: a dep must be a sub domain. Loose: anything else is checked on run time."


def strict_domain_mode() -> bool:
    "Whether the domain inference is strict, see `_strict_mode`."

    return _strict_mode


@ctxl.contextmanager
def strict_domain_inference(strict: bool = True) -> cabc.Generator[None]:
    "Temporarily set the strict mode of the domain checks."

    global _strict_mode

    before, _strict_mode = _strict_mode, strict
    try:
        yield
    finally:
        _strict_mode = before


@typing.dataclass_transform(eq_default=False, field_specifiers=(dcls.field,))
class _OpDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(eq=False)(cls)


class Op[T = typing.Any](_OpDclsMixin, abc.ABC):
    """
    The base class for expressions.

    Opessions refer to those operations that are

    1. Pure.
    2. Operate on batches.

    It can be converted into an `nn.Module` easily.
    """

    __match_args__: typing.ClassVar[tuple[str, ...]]

    __strict_domain__: bool = dcls.field(
        default_factory=strict_domain_mode, init=False, compare=False, repr=False
    )
    "Whether built in strict mode, s.t. the static check holds regardless of the mode on run time."

    def __post_init__(self) -> None:
        # Instantiate the domain, also performs checks.
        _ = self.__domain__

    def __call__(self) -> T:

        return executor()(self)

    def __eq__(self, other: typing.Any) -> bool:
        "Compare to the other using `Op`'s specific keys."
        if not isinstance(other, Op):
            return NotImplemented

        # Compare by type, then the spec then the fields.
        return all(s == o for s, o in zip(self._cmp_keys(), other._cmp_keys()))

    def __hash__(self) -> int:
        "Use the key in op for comparison + the types."
        return hash(tuple(self._cmp_keys()))

    @functools.cached_property
    def __domain__(self) -> Domain:
        self._static_check_domain()
        return self._infer_domain()

    @property
    @abc.abstractmethod
    def __required_domains__(self) -> cabc.Sequence[Domain]:
        """
        The domains required of `__deps__`, the same length and order.
        """

        raise NotImplementedError

    @property
    def __deps__(self) -> tuple[Op, ...]:
        """
        The `Op`s that this current expression depends on, in field order, may repeat.
        This is found automatically by default.
        """

        def gen():
            for fo in _field_ops(self):
                yield from fo.ops

        return tuple(gen())

    @typing.final
    def __order__(self) -> tuple[tuple[Op, Op], ...]:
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
                raise OpDomainMismatch(f"order edge not in deps: {edge}")
        return order

    @functools.cached_property
    @typing.final
    def __pure__(self) -> bool:
        "No order (effect) here, and all deps are pure."

        return not is_effect(self) and all(dep.__pure__ for dep in self.__deps__)

    def _static_check_domain(self) -> None:
        """
        Check the domains of `__deps__` against `__required_domains__`.

        See `check_sub`.
        """

        deps, required = self.__deps__, self.__required_domains__

        if len(deps) != len(required):
            raise OpDomainMismatch(f"{len(deps)=} != {len(required)=}")

        for dep, req in zip(deps, required):
            check_sub(dep.__domain__, req, self.__strict_domain__)

    @abc.abstractmethod
    def _infer_domain(self) -> Domain:
        """
        The output domain, given that `_static_check_domain` passed.
        """

        raise NotImplementedError

    def _effect_order(self) -> tuple[tuple[Op, Op], ...]:
        "Override to make this an effect. `()` is an effect with no order. Default `NotImplemented`, pure."

        return NotImplemented

    @abc.abstractmethod
    def execute(self) -> T:
        """
        Evaluate and compute the result of this expression.
        """

        raise NotImplementedError

    def _flat_key(self):
        """
        Compared fields, flattened; tensors by identity.

        Note that tensor containers would not exist in the flatten
        because they are decomposed into tensors.
        """

        fields = [getattr(self, f.name) for f in dcls.fields(self) if f.compare]
        leaves, spec = tree_flatten(fields)
        return spec, tuple(map(_leaf_key, leaves))

    def _cmp_keys(self):
        "The keys used for comparisons, in order. `type` first because it's cheap."
        yield type(self)
        yield from self._flat_key()

    @property
    def shallow(self):
        "Like `_cmp_keys`, but nested `Op`s are masked, comparing only this node."

        fields = [getattr(self, f.name) for f in dcls.fields(self) if f.compare]
        is_op = lambda obj: isinstance(obj, Op)
        masked = tree_map_only(Op, lambda _: _DEP, fields, is_leaf=is_op)
        leaves, spec = tree_flatten(masked)
        return type(self), spec, tuple(map(_leaf_key, leaves))

    def replace(self, replacement: cabc.Mapping[Op, Op], /) -> Op:
        return OpReplacer(mapping=replacement)(self)

    def post_order(self) -> cabc.Iterator[Op]:
        """
        Get the post order traversal of `Op`, each `Op` yielded once (by equality).

        Deps come before their consumers; shared sub graphs are not revisited.
        """

        seen: set[Op] = set()

        def visit(node: Op) -> cabc.Iterator[Op]:
            if node in seen:
                return

            seen.add(node)

            for dep in node.__deps__:
                yield from visit(dep)

            yield node

        yield from visit(self)


def is_effect(op: Op) -> bool:
    "`op` itself is an effect (defines an `__order__`), not just downstream of one."

    return op.__order__() is not NotImplemented


@dcls.dataclass(frozen=True)
class OpReplacer:
    """
    Replaces the `Op`s in `mapping`.

    Only `Op`s depending on a replaced `Op` are rebuilt (with `dcls.replace`),
    the rest are kept as is. Each `Op` is visited at most once.
    """

    mapping: cabc.Mapping[Op, Op]
    "The `Op`s to replace, and their replacements."

    seen: dict[Op, Op] = dcls.field(default_factory=dict)
    "The result for each `Op` visited so far."

    def __call__(self, op: Op) -> Op:
        if op not in self.seen:
            self.seen[op] = self._maybe_replace(op)

        return self.seen[op]

    def _maybe_replace(self, op: Op) -> Op:
        if op in self.mapping:
            return self.mapping[op]

        changes: dict[str, typing.Any] = {}
        for old in _field_ops(op):
            # Convert also nested `Op`s in containers.
            new = _FieldOps(old.name, tree_map_only(Op, self, old.value))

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
    def ops(self) -> list[Op]:
        "The `Op`s nested in `value`, found by pytree."

        def leaves():
            is_op = lambda f: isinstance(f, Op)
            for leaf in tree_leaves(self.value, is_leaf=is_op):
                if isinstance(leaf, Op):
                    yield leaf

        return list(leaves())


_DEP = object()
"Placeholder for a nested `Op` in `Op.shallow`."


def _leaf_key(leaf: typing.Any) -> typing.Any:
    if isinstance(leaf, torch.Tensor):
        return UnhashableKey(leaf)

    if is_tensor_container(leaf):
        raise TypeError(f"Tensor container should be decomposed: {type(leaf)}")

    return leaf


def _field_ops(op: Op) -> cabc.Iterator[_FieldOps]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldOps(field.name, value)


def check_sub(actual: Domain, required: Domain, strict: bool) -> bool:
    """
    Statically check `actual` against `required`.

    Returns:
        `True` if a sub domain, `False` if not (loose only, checked on run time).

    Raises:
        OpDomainMismatch: if not a sub domain in strict mode.
    """

    if actual.is_sub(required):
        return True

    if strict:
        raise OpDomainMismatch(f"expected {required}, got {actual}")

    return False
