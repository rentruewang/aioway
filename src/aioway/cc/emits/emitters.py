# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway._utils import AnySet, any_set
from aioway.ops import Op
from aioway.t import TSpec, implies

__all__ = ["Emit", "EmitKey", "emit"]

type _EmitLike = cabc.Callable[[TSpec, TSpec], Op]


class EmitKey(typing.NamedTuple):
    "What the inputs must have, exactly. More is fine, see `README.md`."

    observ: TSpec
    action: TSpec

    def matches(self, observ: TSpec, action: TSpec, /) -> bool:
        return implies(observ, self.observ) and implies(action, self.action)

    def register(self, function: _EmitLike, /) -> Emit:
        "The decorator to wrap a function as an `Emit`, with this as its `key`."

        return _FuncEmit(function, self)


_EMITTERS: AnySet[Emit] = any_set()
"The emitters that are considered."


def emit(observ: TSpec, action: TSpec, /) -> cabc.Generator[Op]:
    """
    Emit some candidates based on the given spaces.
    """

    for emitter in _EMITTERS:
        if (result := emitter(observ, action)) is not NotImplemented:
            yield result


@typing.dataclass_transform(frozen_default=True)
class _EmitterDclsMixin:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True)(cls)


class Emit(_EmitterDclsMixin, abc.ABC):
    """
    The base class for `Emit`s.
    """

    @property
    @abc.abstractmethod
    def key(self) -> EmitKey:
        "What the inputs must have."

        raise NotImplementedError

    @typing.final
    def __post_init__(self) -> None:
        self._validate()

    @typing.final
    def __call__(self, observ: TSpec, action: TSpec, /) -> Op:
        if not self.key.matches(observ, action):
            return NotImplemented

        return self.emit(observ, action)

    @abc.abstractmethod
    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        "Emit for the tspecs, which match `key`. Return `NotImplemented` if they are not supported."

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

        _EMITTERS.add(self)
        try:
            yield self
        finally:
            _EMITTERS.discard(self)


class _FuncEmit(Emit):
    "The emitter function."

    function: _EmitLike
    """
    The function to wrap.
    """

    emit_key: EmitKey
    "The `key` to return."

    @property
    def key(self) -> EmitKey:
        return self.emit_key

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        return self.function(observ, action)
