# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import dataclasses as dcls
import itertools
import typing
from collections import abc as cabc

import torch
from torch import nn

from aioway._pytrees import tree_flatten, tree_leaves, tree_map_only
from aioway._utils import LazyKey, UnhashableKey
from aioway.t import RouteFatenMode, dict_tspec, is_fake_mode_on, is_tensor_container
lazy from aioway._signs import BndArgs, Sign, TSpecSign

lazy from ._utils import ModuleKey, module_eq, module_hash
lazy from .execs import executor
lazy from .functions import Function
lazy from .thunks import nn_forward_sign

__all__ = [
    "check_tspecs",
    "Op",
    "ValueOp",
    "ConstOp",
    "tensor_op",
    "value_thunk",
    "tensor_thunk",
    "is_value_thunk",
    "Thunk",
    "EffectMixin",
    "OpTSpecMismatch",
    "OpReplacer",
]


_STAMPS = itertools.count()
"Build order of `Thunk`s, always increasing."


_check_tspecs = False
"Whether `Op` calls are checked against `__tspec_sign__`, see `check_tspecs`."


class OpTSpecMismatch(ValueError):
    "The tspecs of a `Thunk` do not fit, e.g. an HF head with no signature yet."


@dcls.dataclass(eq=False)
class Thunk[T = typing.Any]:
    """
    An `Op` applied lazily on `bound` (values or `Thunk`s, any pytree).
    """

    op: Op[T]
    "The function."

    bound: BndArgs
    "The arguments bound to `op`'s signature, `Thunk`s are deps."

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

        They are used for scheduling the effects (implicit dependencies),
        so inputs are excluded (only state), since inputs are explicit dependencies,
        and thus by default this is only dependent on `op` (its parameters).
        """

        return self.op.parameters()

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


class Op[T = typing.Any](nn.Module, abc.ABC):
    """
    A function: config in `__init__` (modules are submodules), the body in `forward`.

    Called eagerly on real values, or lazily with `thunk`.

    Unlike `nn.Module`, `Op` compares by content.
    So 2 "identical" `Op` registered in the same module it might be deduplicated.
    """

    THUNK: typing.ClassVar[type[Thunk]] = Thunk
    "The `Thunk` type `thunk` builds, `Thunk` by default. Override for a custom `sync`."

    def __init__(self) -> None:
        super().__init__()

        # TSpec checks, no-op outside `check_tspecs`.
        # Hooks are the official way of patching `__call__` in `nn.Module`.
        self.register_forward_pre_hook(_check_args, with_kwargs=True)
        self.register_forward_hook(_check_return)

    def __eq__(self, other) -> bool:
        return isinstance(other, nn.Module) and module_eq(self, other)

    def __hash__(self) -> int:
        return module_hash(self)

    @property
    def __tspec_sign__(self) -> TSpecSign:
        "The tspec signature, checked under `check_tspecs`. `NotImplemented` (default): unchecked."

        return NotImplemented

    @abc.abstractmethod
    def forward(self, *args, **kwargs) -> T:
        raise NotImplementedError

    def thunk(self, *args, **kwargs) -> Thunk[T]:
        "Apply on `args` / `kwargs` (values or `Thunk`s, any pytree) lazily."

        return self.THUNK(self, _thunk_sign(self).bind(*args, **kwargs))

    def apply(self, *args, **kwargs) -> Function:
        "`thunk`, as a function (`FuncInputOp` args become its parameters)."

        return Function(self.thunk(*args, **kwargs))


class ValueOp[T = object](Op[T]):
    "Returns its input `value`, a `typ`."

    def __init__(self, typ: type[T] = object) -> None:
        super().__init__()
        self.typ = typ

    def forward(self, value: T) -> T:
        assert isinstance(value, self.typ), type(value)
        return value


class ConstOp[T = object](Op[T]):
    "Returns `value`, a constant."

    def __init__(self, value: T) -> None:
        super().__init__()
        self.value = value

    def forward(self) -> T:
        return self.value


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


def _thunk_sign(op: Op) -> Sign:
    "The signature `thunk` binds to: `__tspec_sign__`, else `forward`'s."

    if (sign := op.__tspec_sign__) is not NotImplemented:
        return sign

    # Use the `.forward` signature (no types).
    else:
        return nn_forward_sign(op)


def _field_ops(op: Thunk) -> cabc.Iterator[_FieldOps]:
    for field in dcls.fields(op):
        value = getattr(op, field.name)
        yield _FieldOps(field.name, value)


# Utilities ====


def tensor_op() -> ValueOp[torch.Tensor]:
    return ValueOp(torch.Tensor)


def value_thunk(value: typing.Any) -> Thunk:
    "`value`, as a `Thunk`."
    return ValueOp().thunk(value)


def tensor_thunk(tensor: torch.Tensor) -> Thunk[torch.Tensor]:
    "`tensor`, as a `Thunk`."
    return tensor_op().thunk(tensor)


def is_value_thunk(thunk: Thunk) -> bool:
    "Whether `thunk` applies a `ValueOp`."
    return isinstance(thunk.op, ValueOp)


@ctxl.contextmanager
def check_tspecs() -> cabc.Generator[None]:
    "Check every `Op` call (eager or lazy) against its `__tspec_sign__` in this scope."

    global _check_tspecs

    before = _check_tspecs
    _check_tspecs = True
    try:
        yield
    finally:
        _check_tspecs = before


def _check_args(op: Op, args, kwargs, /) -> None:
    if not _check_tspecs or (sign := op.__tspec_sign__) is NotImplemented:
        return

    bound = sign.bind(*args, **kwargs)
    with _route_if_fake():
        dict_tspec(sign.args_annot()).assert_is_in(bound.arguments)


def _check_return(op: Op, args, output, /) -> None:
    if not _check_tspecs or (sign := op.__tspec_sign__) is NotImplemented:
        return

    with _route_if_fake():
        sign.return_annotation.assert_is_in(output)


def _route_if_fake() -> typing.ContextManager:
    # Value checks on fake tensors are data dependent: route them. Real ones run as is.
    return RouteFatenMode().activate() if is_fake_mode_on() else ctxl.nullcontext()
