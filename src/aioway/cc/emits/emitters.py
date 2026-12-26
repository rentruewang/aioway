# Copyright (c) AIoWay Authors - All Rights Reserved

import abc
import collections
import contextlib as ctxl
import dataclasses as dcls
import typing
from collections import abc as cabc

from aioway._utils import AnySet, any_set
from aioway.ops import Op
from aioway.t import DTypeTSpec, NotTSpec, OrTSpec, TSpec, cnf

__all__ = [
    "Emit",
    "EmitKey",
    "emit",
    "emitter_function",
]

type _EmitOp = cabc.Callable[[TSpec, TSpec], Op]


class EmitKey(typing.NamedTuple):
    """
    The parts the inputs must have, more is fine.
    Dtypes must be equal, others (shape, range) must be there, with any value.
    """

    observ: TSpec
    action: TSpec


type _Parts = frozenset[tuple[str, TSpec | type[TSpec]]]
"What the observation and the action have, see `_parts`."

_EMITTERS: dict[_Parts, AnySet[Emit]] = collections.defaultdict(any_set)
"The emitters that are considered, by the parts they need."


def emit(observ: TSpec, action: TSpec, /) -> cabc.Generator[Op]:
    """
    Emit some candidates based on the given spaces.
    """

    parts = _parts(observ, action)

    for needs, emitters in _EMITTERS.items():
        if not needs <= parts:
            continue

        for emitter in emitters:
            if (result := emitter.emit(observ, action)) is not NotImplemented:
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
        if not _parts(*self.key) <= _parts(observ, action):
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

        emitters = _EMITTERS[_parts(*self.key)]
        emitters.add(self)
        try:
            yield self
        finally:
            emitters.discard(self)


class _FuncEmit(Emit):
    "The emitter function."

    function: _EmitOp
    """
    The function to wrap.
    """

    observ: TSpec
    "What the observation must have."

    action: TSpec
    "What the action must have."

    @property
    def key(self) -> EmitKey:
        return EmitKey(self.observ, self.action)

    def emit(self, observ: TSpec, action: TSpec, /) -> Op:
        return self.function(observ, action)


def emitter_function(*, observ: TSpec, action: TSpec) -> cabc.Callable[[_EmitOp], Emit]:
    "The decorator to wrap a function as an `Emit`, with `(observ, action)` as its `key`."

    return lambda function: _FuncEmit(function, observ, action)


def _parts(observ: TSpec, action: TSpec, /) -> _Parts:
    "The parts of both `cnf`s. Only the type if the value doesn't matter."

    exact = DTypeTSpec | OrTSpec | NotTSpec

    return frozenset(
        (side, part if isinstance(part, exact) else type(part))
        for side, tspec in [("observ", observ), ("action", action)]
        for part in cnf(tspec)
    )
