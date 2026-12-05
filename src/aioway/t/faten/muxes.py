# Copyright (c) AIoWay Authors - All Rights Reserved

"`FatenMux`, dispatching a `Faten` to the handler registered for its exact class, and core aten op coverage."

import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

import loguru as L
import torch
from torch import _ops

from aioway.t.guards import is_core_aten_op

from .faten import Faten, all_fatens, op_to_faten

__all__ = ["FatenMux", "core_aten_ops", "uncovered_core_ops"]

type _FatenHandler[R] = cabc.Callable[[typing.Any], R]


@typing.final
@dcls.dataclass
class FatenMux[R]:
    """
    A mux over `Faten` classes. One instance per concern (and per backend).

    This makes it easy to add new backends (IR change slower than backends).

    Handlers are looked up by the exact class of the `Faten`.
    If not found, the handler of `FatenUnknown` is used if registered, else raise.
    """

    name: str
    "The name of the mux, for error messages."

    mux: dict[type[Faten], _FatenHandler[R]] = dcls.field(default_factory=dict)

    def __contains__(self, op) -> bool:
        if isinstance(op, type) and issubclass(op, Faten):
            return op in self.mux

        if isinstance(op, _ops.OpOverload):
            return op_to_faten(op) in self.mux

        return False

    def __call__(self, faten: Faten, /) -> R:
        assert isinstance(faten, Faten)

        # Implemented = key in self.
        if (key := type(faten)) in self.mux:
            L.logger.trace(
                "`{}` mux: handler for `{}` found.", self.name, type(faten).__name__
            )

        # Uses the unknown handler (our special key `FatenUnknown`).
        elif self.implements_unknown:
            key = FatenUnknown

        else:
            raise KeyError(
                f"{self.name}: no handler for {type(faten).__name__}, and no unknown handler."
            )

        fn = self.mux[key]
        return fn(faten)

    def register[F: Faten](
        self, *classes: type[F]
    ) -> cabc.Callable[[cabc.Callable[[F], R]], cabc.Callable[[F], R]]:
        """
        Register the decorated function as the handler for `classes`.

        Only `Faten` classes with an `OP`, or `FatenUnknown` alone (see `unknown`), can be registered, once each.
        """

        def deco(fn: cabc.Callable[[F], R]) -> cabc.Callable[[F], R]:
            # The unknown handler.
            if classes == (FatenUnknown,):
                if self.implements_unknown:
                    raise KeyError(f"{self.name}: unknown handler already registered.")

                L.logger.trace("`{}` mux: registering unknown handler.", self.name)
                self.mux[FatenUnknown] = fn
                return fn

            # Normal registering. Cannot contain the internal `FatenUnknown`.
            for cls in classes:
                assert cls is not FatenUnknown, "Register `FatenUnknown` alone."

                # Skip OP that is not a `torch.ops.aten.*`.
                # This allows disabling implementation on torch versions.
                if cls.OP is NotImplemented:
                    continue

                # Does not allow repeated registering.
                if cls in self.mux:
                    raise KeyError(f"{self.name}: {cls.__name__} already registered.")

                L.logger.trace(
                    "`{}` mux: registering handler for `{}`.", self.name, cls.__name__
                )
                self.mux[cls] = fn

            return fn

        return deco

    def unknown(self, fn: cabc.Callable[[Faten], R]) -> cabc.Callable[[Faten], R]:
        "Same as `register(FatenUnknown)`, also used for the classes without a handler."

        self.register(FatenUnknown)(fn)
        return fn

    @property
    def implements_unknown(self) -> bool:
        "Whether the handler of `FatenUnknown` is registered."

        return FatenUnknown in self.mux

    @property
    def implemented_ops(self) -> cabc.Set[type[Faten]]:
        return self.mux.keys()

    @property
    def unknown_ops(self) -> list[_ops.OpOverload]:
        """
        The `OP`s of the `Faten` classes without a handler, which use the unknown handler.
        """

        return sorted(
            (cls.OP for cls in all_fatens() if cls not in self.mux),
            key=lambda op: op.name(),
        )


@typing.final
class FatenUnknown(Faten):
    """
    The `Faten` for aten ops without a dedicated `Faten` subclass.

    Not exported in `__all__`.
    """

    op: _ops.OpOverload
    "The aten op, per instance as it varies."

    args: tuple
    kwargs: dict

    @typing.override
    def unpack(self) -> tuple[_ops.OpOverload, tuple, dict]:
        return self.op, self.args, self.kwargs


@functools.cache
def core_aten_ops() -> frozenset[_ops.OpOverload]:
    """
    All the core aten overloads (tagged `torch.Tag.core`) in the installed `torch`.
    """

    result: set[_ops.OpOverload] = set()

    for qualname in torch._C._dispatch_get_all_op_names():
        namespace, _, name = qualname.partition("::")

        if namespace != "aten":
            continue

        packet, _, overload = name.partition(".")
        op = getattr(getattr(torch.ops.aten, packet), overload or "default")

        if is_core_aten_op(op):
            result.add(op)

    return frozenset(result)


def uncovered_core_ops() -> frozenset[_ops.OpOverload]:
    """
    The core aten overloads without a `Faten` class.
    """

    return core_aten_ops() - {sub.OP for sub in all_fatens()}
