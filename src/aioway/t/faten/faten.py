# Copyright (c) AIoWay Authors - All Rights Reserved

"The module containing `Faten` (fake aten), typed argument records of aten ops."

import dataclasses as dcls
import typing
from collections import abc as cabc

import torch
from torch import _ops
from torch.torch_version import TorchVersion

__all__ = ["Faten", "all_fatens", "since"]

Scalar = int | float | bool


_OP_TO_FATEN: dict[_ops.OpOverload, type[Faten]] = {}
"Each op maps to at most one `Faten` class."


@typing.dataclass_transform(frozen_default=True)
class _FatenDclsMixin:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Identity `eq` / `hash`: fields can be lists (unhashable).
        _ = dcls.dataclass(repr=False, frozen=True, eq=False)(cls)

        # We know that cls must be `Faten`.
        if typing.TYPE_CHECKING:
            assert issubclass(cls, Faten)

        # `OP is NotImplemented` => treated as abstract.
        if cls.OP is NotImplemented:
            return

        if (existing := _OP_TO_FATEN.setdefault(cls.OP, cls)) is not cls:
            raise TypeError(
                f"{cls.OP} already has `Faten` class `{existing.__name__}`, "
                f"cannot add `{cls.__name__}`."
            )


class Faten(_FatenDclsMixin):
    """
    `Faten` (fake aten) are typed argument records of `torch.ops.aten.*` operators.

    Each subclass mirrors the schema of `OP` with dataclass fields (in schema order),
    which gives typing support and validates that `torch` hasn't changed the schema.

    Behavior (repr, call, cost) lives in `FatenMux`es, keyed by the exact subclass.
    This mimics the visitor pattern of implementing 1 method at a time.
    """

    OP: typing.ClassVar[_ops.OpOverload] = NotImplemented
    """
    The `torch.ops.aten.*` operator that maps to the current `Faten`.
    If `NotImplemented`, this class is not registered for any op.
    """

    def unpack(self) -> tuple[_ops.OpOverload, tuple, dict]:
        """
        The `(op, args, kwargs)` that calls the aten op. No deepcopy.
        """

        # Shallow, unlike `dcls.asdict`, which deep copies the tensors.
        kwargs = {f.name: getattr(self, f.name) for f in dcls.fields(self)}
        return type(self).OP, (), kwargs


@typing.final
class _FatenMissing(Faten):
    """
    The `Faten` for aten ops without a dedicated `Faten` subclass.
    """

    op: _ops.OpOverload
    "The aten op, per instance as it varies."

    args: tuple
    kwargs: dict

    @typing.override
    def unpack(self) -> tuple[_ops.OpOverload, tuple, dict]:
        return self.op, self.args, self.kwargs


def all_fatens(cls: type[Faten] = Faten) -> cabc.Generator[type[Faten]]:
    """
    Walk the subclass tree, yielding the subclasses with an `OP`.
    """

    for sub in cls.__subclasses__():
        if sub.OP is not NotImplemented:
            yield sub

        yield from all_fatens(sub)


def since(
    version: TorchVersion, op: cabc.Callable[[], _ops.OpOverload], /
) -> _ops.OpOverload:
    """
    The `OP` of a `Faten` added in torch `version`.
    On older torch, `NotImplemented`, so the class is treated as abstract.

    `op` is lazy, because the op does not exist on older torch.

    Example: `OP = since(TorchVersion("2.15"), lambda: ops.aten.foo.default)`.
    """

    if torch.__version__ < version:
        return NotImplemented

    return op()
