# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import dataclasses as dcls
import itertools
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway._pytrees import (
    GetAttrKey,
    PyTreeDictMixin,
    tree_flatten,
    tree_leaves,
    tree_map_only,
)
from aioway._utils import LazyKey, UnhashableKey
from aioway.t import is_tensor_container

lazy from ._utils import ModuleKey, module_config
lazy from .execs import executor

__all__ = [
    "Op",
    "Thunk",
    "OpThunk",
    "EffectMixin",
    "OpTSpecMismatch",
    "OpReplacer",
]


class OpTSpecMismatch(ValueError):
    "The tspecs of a `Thunk` do not fit, e.g. an HF head with no signature yet."


class Op[T = typing.Any](PyTreeDictMixin, nn.Module, abc.ABC):
    """
    A function: config in `__init__` (modules are submodules), the body in `forward`.

    Called eagerly on real values, or lazily with `thunk`.
    A pytree node: its config (attributes, submodules) are the children, compared in `Thunk` keys.
    """

    _PY_TREE_KEY = GetAttrKey

    @abc.abstractmethod
    def forward(self, *args, **kwargs) -> T:
        raise NotImplementedError

    def thunk(self, *args, **kwargs) -> OpThunk[T]:
        "Apply on `args` / `kwargs` (values or `Thunk`s, any pytree) lazily."

        return OpThunk(self, args, kwargs)

    def sync(self) -> cabc.Iterable[torch.Tensor]:
        """
        The mod/ref set in compiler. Merged (since we do not need extensive reordering).
        Since tensors are the only resources we care about, it's a set of tensors.

        There are used for scheduling the effects (implicit dependencies),
        so inputs are exluded, because they are already explicit dependencies.
        """

        return self.parameters()

    @typing.override
    def _tree_dict(self) -> dict[str, typing.Any]:
        "Config and submodules, by name. Submodules are `ModuleKey` leaves."

        attrs = module_config(self) | dict(self.named_children())
        return {name: attrs[name] for name in sorted(attrs)}

    @property
    @typing.override
    def _tree_context(self) -> None:
        return None

    @classmethod
    @typing.override
    def _tree_from_dict(cls, mapping: dict[str, typing.Any], context) -> typing.Self:
        # Not `__init__`, its arguments can differ from the attributes.
        op = cls.__new__(cls)
        nn.Module.__init__(op)
        for name, value in mapping.items():
            setattr(op, name, value)
        return op


_STAMPS = itertools.count()
"Build order of `Thunk`s, always increasing."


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

    __stamp__: int = dcls.field(
        default_factory=lambda: next(_STAMPS), kw_only=True, compare=False, repr=False
    )
    "Build order. `Thunk`s sharing a `sync` tensor run in this order (see `DagOpExec`)."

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

    def sync(self) -> cabc.Iterable[torch.Tensor]:
        """
        The mod/ref set in compiler. Merged (since we do not need extensive reordering).
        Since tensors are the only resources we care about, it's a set of tensors.
        """

        return ()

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


class OpThunk[T = typing.Any](Thunk[T]):
    """
    An `Op` applied lazily on `args` / `kwargs` (values or `Thunk`s, any pytree).
    """

    op: Op[T]
    "The function."

    args: tuple[typing.Any, ...] = ()
    "Positional arguments, `Thunk`s are deps."

    kwargs: dict[str, typing.Any] = dcls.field(default_factory=dict)
    "Keyword arguments, `Thunk`s are deps."

    @typing.override
    def sync(self) -> cabc.Iterable[torch.Tensor]:
        return self.op.sync()

    @typing.override
    def execute(self) -> T:
        """
        Evaluate the deps, then call `op`.
        """

        is_op = lambda obj: isinstance(obj, Thunk)
        args, kwargs = tree_map_only(
            Thunk, lambda t: t(), (self.args, self.kwargs), is_leaf=is_op
        )
        return self.op(*args, **kwargs)


class EffectMixin:
    "Marks a `Thunk` returning nothing, run for its effect (rendered as a statement by `codes`)."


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
            new = _FieldOps(
                old.name, tree_map_only(Thunk, self, old.value, is_leaf=_is_leaf)
            )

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
            for leaf in tree_leaves(self.value, is_leaf=_is_leaf):
                if isinstance(leaf, Thunk):
                    yield leaf

        return list(leaves())


def _leaf_key(leaf: typing.Any) -> typing.Any:
    if isinstance(leaf, torch.Tensor):
        return UnhashableKey(leaf)

    if isinstance(leaf, nn.Module):
        return ModuleKey(leaf)

    if is_tensor_container(leaf):
        raise TypeError(f"Tensor container should be decomposed: {type(leaf)}")

    return leaf


def _field_ops(op: Thunk) -> cabc.Iterator[_FieldOps]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldOps(field.name, value)


def _is_leaf(obj: typing.Any) -> bool:
    "`Thunk`s and `Op`s are not descended into, when looking for deps."
    return isinstance(obj, Thunk | Op)
