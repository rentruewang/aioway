# Copyright (c) AIoWay Authors - All Rights Reserved

import dataclasses as dcls
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway._pytrees import tree_flatten, tree_leaves, tree_map_only
from aioway._signs import BndArgs, Sign
from aioway._utils import LazyKey, UnhashableKey
from aioway.t import is_tensor_container

from .ops import Op, ValueOp, tensor_op
lazy from ._utils import ModuleKey
lazy from .calls import nn_forward_sign
lazy from .execs import executor
lazy from .funcs import Func

__all__ = [
    "Thunk",
    "ThunkReplacer",
    "thunk",
    "exec_thunk",
    "value_thunk",
    "tensor_thunk",
    "is_value_thunk",
]


@dcls.dataclass(eq=False)
class Thunk[T = typing.Any]:
    """
    An `Op` applied lazily on `bound` (values or `Thunk`s, any pytree).
    """

    op: Op[T]
    "The function."

    bound: BndArgs
    "The arguments bound to `op`'s signature, `Thunk`s are deps."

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
            for fo in _field_thunks(self):
                yield from fo.thunks

        return tuple(gen())

    def execute(self) -> T:
        """
        Evaluate the deps, then call `op`.

        Compared to `__call__` whose behavior is customized byb `OpExec`,
        this method defines the most straightforward recursive behavior,
        and should only be called externally by `OpExec`s (as a recursion base case).
        """

        bound = tree_map_only(
            Thunk, lambda t: t(), self.bound, is_leaf=lambda obj: isinstance(obj, Thunk)
        )
        return self.op(*bound.args, **bound.kwargs)

    @property
    def args(self) -> tuple[typing.Any, ...]:
        "Positional arguments, `Thunk`s are deps."

        return self.bound.args

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        "Keyword arguments, `Thunk`s are deps."

        return self.bound.kwargs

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
        return ThunkReplacer(mapping=replacement)(self)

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


@dcls.dataclass(frozen=True)
class ThunkReplacer:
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
        for old in _field_thunks(op):
            # Convert also nested `Thunk`s in containers.
            new = _FieldThunks(old.name, tree_map_only(Thunk, self, old.value))

            # Replacement has happened.
            olds, news = old.thunks, new.thunks
            if len(olds) != len(news) or any(o is not n for o, n in zip(olds, news)):
                changes[new.name] = new.value

        # All children unchanged, and `op` itself is not replaced.
        if not changes:
            return op

        return dcls.replace(op, **changes)


@dcls.dataclass(frozen=True)
class _FieldThunks:
    name: str
    "The field name."

    value: typing.Any
    "The field value."

    @property
    def thunks(self) -> list[Thunk]:
        "The `Thunk`s nested in `value`, found by pytree."

        def leaves():
            for leaf in tree_leaves(self.value, is_leaf=lambda f: isinstance(f, Thunk)):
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


def _field_thunks(op: Thunk) -> cabc.Iterator[_FieldThunks]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldThunks(field.name, value)


# Utilities ====


def thunk[T](op: Op[T], /, *args, **kwargs) -> Thunk[T]:
    "Apply `op` on `args` / `kwargs` (values or `Thunk`s, any pytree) lazily. A `Func` is inlined."

    if isinstance(op, Func):
        return op.inline(*args, **kwargs)

    return Thunk(op, _thunk_sign(op).bind(*args, **kwargs))


def exec_thunk[T](thunk: Thunk[T]) -> T:
    "Evaluate `thunk`."

    return thunk()


def value_thunk(value: typing.Any) -> Thunk:
    "`value`, as a `Thunk`."
    return thunk(ValueOp(), value)


def tensor_thunk(tensor: torch.Tensor) -> Thunk[torch.Tensor]:
    "`tensor`, as a `Thunk`."
    return thunk(tensor_op(), tensor)


def is_value_thunk(thunk: Thunk) -> bool:
    "Whether `thunk` applies a `ValueOp`."
    return isinstance(thunk.op, ValueOp)


def _thunk_sign(op: Op) -> Sign:
    "The signature `thunk` binds to: `__tspec_sign__`, else `forward`'s."

    if (sign := op.__tspec_sign__) is not NotImplemented:
        return sign

    # Use the `.forward` signature (no types).
    else:
        return nn_forward_sign(op)
