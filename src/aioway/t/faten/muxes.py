# Copyright (c) AIoWay Authors - All Rights Reserved

"`AtenMux`, dispatching a `Faten` to the handler registered for its exact class."

import dataclasses as dcls
import typing
from collections import abc as cabc

import loguru as L

from .faten import Faten, _FatenMissing

__all__ = ["FatenMux"]


@typing.final
@dcls.dataclass
class FatenMux[R]:
    """
    A mux over `Faten` classes. One instance per concern (and per backend).

    Handlers are looked up by the exact class of the `Faten`.
    Ops without a `Faten` class use the missing handler.
    If not found, the default is used if registered, else raise.
    """

    name: str
    "The name of the mux, for error messages."

    _handlers: dict[type[Faten], cabc.Callable[[typing.Any], R]] = dcls.field(
        default_factory=dict
    )
    _default: cabc.Callable[[Faten], R] | None = None
    _missing: cabc.Callable[[_FatenMissing], R] | None = None

    def register[F: Faten](
        self, *classes: type[F]
    ) -> cabc.Callable[[cabc.Callable[[F], R]], cabc.Callable[[F], R]]:
        """
        Register the decorated function as the handler for `classes`.

        Only `Faten` classes with an `OP` can be registered, once each.
        Ops without a `Faten` class go to `missing`.
        """

        def deco(fn: cabc.Callable[[F], R]) -> cabc.Callable[[F], R]:
            for cls in classes:
                if cls.OP is NotImplemented:
                    raise TypeError(
                        f"{self.name}: `{cls.__name__}` is not a `Faten` class with an `OP`."
                    )

                if cls in self._handlers:
                    raise KeyError(f"{self.name}: {cls.__name__} already registered.")

                L.logger.debug(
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

        L.logger.debug("`{}` mux: registering default handler.", self.name)
        self._default = fn
        return fn

    def missing(
        self, fn: cabc.Callable[[_FatenMissing], R]
    ) -> cabc.Callable[[_FatenMissing], R]:
        """
        Register the decorated function as the handler for ops without a `Faten` class.
        """

        if self._missing is not None:
            raise KeyError(f"{self.name}: missing already registered.")

        L.logger.debug("`{}` mux: registering missing handler.", self.name)
        self._missing = fn
        return fn

    def __call__(self, faten: Faten, /) -> R:
        if isinstance(faten, _FatenMissing) and self._missing is not None:
            L.logger.trace(
                "`{}` mux: using missing handler for {}.", self.name, faten.op
            )
            return self._missing(faten)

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
