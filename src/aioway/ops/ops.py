# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

from aioway._pytrees import tree_leaves, tree_map_only
from aioway._utils import AnyDict, any_dict

from .domains import Domain, UnitDomain
lazy from .execs import executor

__all__ = ["Op", "PureOp", "EffectOp", "OpDomainMismatch", "OpReplacer"]


class OpDomainMismatch(ValueError):
    "The exception is raised by `__domain__` to signal `Op` is invalid."


@typing.dataclass_transform()
class _OpDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass()(cls)


class Op[T = typing.Any](_OpDclsMixin, abc.ABC):
    """
    The base class for expressions.

    Opessions refer to those operations that are

    1. Pure.
    2. Operate on batches.

    It can be converted into an `nn.Module` easily.
    """

    __match_args__: typing.ClassVar[tuple[str, ...]]

    def __post_init__(self) -> None:
        # Instantiate the domain, also performs checks.
        _ = self.__domain__

    def __call__(self) -> T:

        return executor()(self)

    @property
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
        The `Op`s that this current expression depends on, each appears once.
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

        ids = {id(dep) for dep in self.__deps__}
        for edge in order:
            if not all(id(op) in ids for op in edge):
                raise OpDomainMismatch(f"order edge not in deps: {edge}")
        return order

    @functools.cached_property
    @typing.final
    def __pure__(self) -> bool:
        "No order (effect) here, and all deps are pure."

        return self._self_pure and all(dep.__pure__ for dep in self.__deps__)

    def _static_check_domain(self) -> None:
        """
        Check the domains of `__deps__` against `__required_domains__`.

        A sub domain is a match.
        A super domain (e.g. `ANY`) may match, checked by `DomainReqs.check` on run time.

        Raises:
            OpDomainMismatch: if neither a sub domain nor a super domain.
        """

        deps, required = self.__deps__, self.__required_domains__

        if len(deps) != len(required):
            raise OpDomainMismatch(f"{len(deps)=} != {len(required)=}")

        for dep, req in zip(deps, required):
            actual = dep.__domain__

            # For `<=` case, it's legal.
            # For `>` case, need a run time check, so, not now.
            if actual.is_sub(req) or req.is_sub(actual):
                continue

            raise OpDomainMismatch(f"expected {req}, got {actual}")

    @abc.abstractmethod
    def _infer_domain(self) -> Domain:
        """
        The output domain, given that `_static_check_domain` passed.
        """

        raise NotImplementedError

    @property
    def _self_pure(self) -> bool:
        return self.__order__() is NotImplemented

    def _effect_order(self) -> tuple[tuple[Op, Op], ...]:
        "Override to make this an effect. `()` is an effect with no order. Default `NotImplemented`, pure."

        return NotImplemented

    @abc.abstractmethod
    def execute(self) -> T:
        """
        Evaluate and compute the result of this expression.
        """

        raise NotImplementedError

    def replace(self, replacement: AnyDict[Op, Op], /) -> Op:
        return OpReplacer(mapping=replacement)(self)

    def post_order(self) -> cabc.Iterator[Op]:
        """
        Get the post order traversal of `Op`.
        """

        for dep in self.__deps__:
            yield from dep.post_order()

        yield self


class PureOp[T = typing.Any](Op[T], abc.ABC):
    """
    An `Op` that computes a value from pure inputs only. Deps run in any order.
    """

    @typing.override
    def _static_check_domain(self) -> None:
        for dep in self.__deps__:
            if not dep.__pure__:
                raise OpDomainMismatch(f"pure op got an effect: {dep}")

        super()._static_check_domain()


class EffectOp[T = None](Op[T], abc.ABC):
    """
    An `Op` with effects, e.g. a backward or an optimizer step. Accepts any input, outputs a `UnitDomain`.

    The effects must only touch the `Op`'s own deps. Deps run in order.
    Default output is `None` (`UnitDomain`), depend on it to run after it.
    """

    @typing.override
    def _effect_order(self) -> tuple[tuple[Op, Op], ...]:
        deps = self.__deps__
        return tuple(zip(deps, deps[1:]))

    @typing.override
    def _infer_domain(self) -> Domain:
        return UnitDomain()

    @abc.abstractmethod
    @typing.override
    def execute(self) -> T:
        raise NotImplementedError


@dcls.dataclass(frozen=True)
class OpReplacer:
    """
    Replaces the `Op`s in `mapping`.

    Only `Op`s depending on a replaced `Op` are rebuilt (with `dcls.replace`),
    the rest are kept as is. Each `Op` is visited at most once.
    """

    mapping: AnyDict[Op, Op]
    "The `Op`s to replace, and their replacements."

    seen: AnyDict[Op, Op] = dcls.field(default_factory=any_dict)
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


def _field_ops(op: Op) -> cabc.Iterator[_FieldOps]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldOps(field.name, value)
