# Copyright (c) AIoWay Authors - All Rights Reserved

"`FatenMux`, dispatching a `Faten` to the handler registered for its exact class, and core aten op coverage."

import dataclasses as dcls
import functools
import typing
from collections import abc as cabc

import loguru as L
import torch
from torch import _ops

from .faten import Faten, all_fatens

__all__ = ["FatenMux", "core_aten_ops", "uncovered_core_ops"]


@typing.final
@dcls.dataclass
class FatenMux[R]:
    """
    A mux over `Faten` classes. One instance per concern (and per backend).

    Handlers are looked up by the exact class of the `Faten`.
    If not found (including ops without a `Faten` class), the default is used if registered, else raise.
    """

    name: str
    "The name of the mux, for error messages."

    _handlers: dict[type[Faten], cabc.Callable[[typing.Any], R]] = dcls.field(
        default_factory=dict
    )
    _default: cabc.Callable[[Faten], R] | None = None

    def register[F: Faten](
        self, *classes: type[F]
    ) -> cabc.Callable[[cabc.Callable[[F], R]], cabc.Callable[[F], R]]:
        """
        Register the decorated function as the handler for `classes`.

        Only `Faten` classes with an `OP` can be registered, once each.
        Ops without a `Faten` class go to the default.
        """

        def deco(fn: cabc.Callable[[F], R]) -> cabc.Callable[[F], R]:
            for cls in classes:
                if cls.OP is NotImplemented:
                    raise TypeError(
                        f"{self.name}: `{cls.__name__}` is not a `Faten` class with an `OP`."
                    )

                if cls in self._handlers:
                    raise KeyError(f"{self.name}: {cls.__name__} already registered.")

                L.logger.trace(
                    "`{}` mux: registering handler for `{}`.", self.name, cls.__name__
                )
                self._handlers[cls] = fn

            return fn

        return deco

    def default(self, fn: cabc.Callable[[Faten], R]) -> cabc.Callable[[Faten], R]:
        """
        Register the decorated function as the default handler.
        """

        if self._default is not None:
            raise KeyError(f"{self.name}: default already registered.")

        L.logger.trace("`{}` mux: registering default handler.", self.name)
        self._default = fn
        return fn

    def uses_default(self) -> list[_ops.OpOverload]:
        """
        The `OP`s of the `Faten` classes without a handler, which use the default.
        """

        return sorted(
            (cls.OP for cls in all_fatens() if cls not in self._handlers),
            key=lambda op: op.name(),
        )

    def __call__(self, faten: Faten, /) -> R:
        if (fn := self._handlers.get(type(faten))) is not None:
            L.logger.trace(
                "`{}` mux: handler for `{}` found.", self.name, type(faten).__name__
            )
            return fn(faten)

        if self._default is not None:
            L.logger.trace(
                "`{}` mux: using default for `{}`.", self.name, type(faten).__name__
            )
            return self._default(faten)

        raise NotImplementedError(
            f"{self.name}: no handler for {type(faten).__name__}, and no default."
        )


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

        if torch.Tag.core in op.tags:
            result.add(op)

    return frozenset(result)


def uncovered_core_ops() -> frozenset[_ops.OpOverload]:
    """
    The core aten overloads without a `Faten` class.
    """

    return core_aten_ops() - {sub.OP for sub in all_fatens()}
