# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway._utils import AnySet, any_set
from aioway.cmds.cmds import func_cmd
from aioway.ops import OpFunc
from aioway.t import Domain, InexactShape, strip_refine

__all__ = [
    "EmitKey",
    "Emit",
    "emit_one",
    "emit",
    "emitter_function",
]

_EMITTERS: dict[EmitKey, AnySet[Emit]] = {}
"The emitters that are considered, by key."

type _EmitOpFunc[O, A] = cabc.Callable[[O, A], OpFunc]


@func_cmd()
def emit_one(observ: Domain, action: Domain) -> OpFunc:
    """
    A convenient wrapper to only emit the first target found.
    """

    for func in emit(observ, action):
        return func

    raise ValueError(f"No candidate found for {observ=} and {action=}.")


def emit(observ: Domain, action: Domain, /) -> cabc.Generator[OpFunc]:
    """
    Emit some candidates based on the given spaces.
    """

    for emitter in _EMITTERS.get(
        EmitKey(strip_refine(observ), strip_refine(action)), []
    ):
        if (result := emitter(observ, action)) is not NotImplemented:
            yield result


@dcls.dataclass(frozen=True)
class EmitKey:
    "`(observ, action)` without values (`strip_value`)."

    observ: Domain
    action: Domain

    def __post_init__(self) -> None:
        if self.observ != strip_refine(self.observ):
            raise ValueError(
                f"Observation's key has values, use `strip_value`: {self.observ=}."
            )

        if self.action != strip_refine(self.action):
            raise ValueError(
                f"Action's key has values, use `strip_value`: {self.action=}."
            )


@typing.dataclass_transform(frozen_default=True)
class _EmitterDclsMixin:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True)(cls)


class Emit[O: Domain, A: Domain](_EmitterDclsMixin, abc.ABC):
    """
    The base class for `Emit`s.

    `key` is the domains it takes,
    other domains get `NotImplemented` without calling `emit`.
    """

    @typing.final
    def __post_init__(self) -> None:
        self._validate()

    @typing.final
    def __call__(self, observ: Domain, action: Domain, /) -> OpFunc:
        if EmitKey(strip_refine(observ), strip_refine(action)) != self.key:
            return NotImplemented

        # Emitters need exact shapes, a glob means unsupported.
        try:
            return self.emit(typing.cast(O, observ), typing.cast(A, action))
        except InexactShape:
            return NotImplemented

    @property
    @abc.abstractmethod
    def key(self) -> EmitKey:
        "The domains taken, without values."

        raise NotImplementedError

    @abc.abstractmethod
    def emit(self, observ: O, action: A, /) -> OpFunc:
        """
        Emit for the domains in the annotations.
        Return `NotImplemented` if they are still not supported.
        """

        raise NotImplementedError

    def _validate(self) -> None:
        """
        Subclass can overwrite this to perform additional checks.
        """

    @ctxl.contextmanager
    def consider(self) -> cabc.Generator[typing.Self]:
        """
        Consider the current instance of emitter.
        """

        emitters = _EMITTERS.setdefault(self.key, any_set())
        emitters.add(self)
        try:
            yield self
        finally:
            emitters.discard(self)


class _FuncEmitter[O: Domain, A: Domain](Emit[O, A]):
    "The emitter function."

    function: _EmitOpFunc[O, A]
    """
    The function to wrap, its annotations are the domains taken.
    """

    function_key: EmitKey
    "The key of `function`."

    @property
    def key(self) -> EmitKey:
        return self.function_key

    def emit(self, observ: O, action: A, /) -> OpFunc:
        return self.function(observ, action)


def emitter_function[O: Domain, A: Domain](
    key: EmitKey, /
) -> cabc.Callable[[_EmitOpFunc[O, A]], Emit[O, A]]:
    "The decorator function to wrap a function as an `Emit` under `key`."

    def decorator(function: _EmitOpFunc[O, A], /) -> Emit[O, A]:
        return _FuncEmitter(function, key)

    return decorator
