# Copyright (c) AIoWay Authors - All Rights Reserved

"Rules: the first rule that `handles` an item `process`es it."

import typing
from collections import abc as cabc

__all__ = ["Rule", "AdHocRule", "RuleList"]


class Rule[I = typing.Any, O = typing.Any](typing.Protocol):
    "Computes `O` from the `I` items it `handles`."

    # Properties (read only) so that `NamedTuple` fields and methods both match.
    @property
    def handles(self) -> cabc.Callable[[I], bool]:
        "Whether this rule applies to an item."
        ...

    @property
    def process(self) -> cabc.Callable[[I], O]:
        "Compute the result for an item this rule `handles`."
        ...


class AdHocRule[I = typing.Any, O = typing.Any](typing.NamedTuple):
    "A `Rule` from 2 functions."

    handles: cabc.Callable[[I], bool]
    process: cabc.Callable[[I], O]


class RuleList[I = typing.Any, O = typing.Any](cabc.MutableSequence[Rule[I, O]]):
    "Rules tried in order, the first that `handles` an item `process`es it."

    def __init__(
        self,
        rules: cabc.Iterable[Rule[I, O]] = (),
        /,
        *,
        fallback: cabc.Callable[[I], O] | None = None,
    ) -> None:
        self._rules = list(rules)
        self._fallback = fallback

    def __call__(self, item: I, /) -> O:
        for rule in self._rules:
            if rule.handles(item):
                return rule.process(item)

        if self._fallback is None:
            raise LookupError(f"No rule handles {item!r}.")

        return self._fallback(item)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._rules!r}, fallback={self._fallback!r})"

    def __len__(self) -> int:
        return len(self._rules)

    @typing.overload
    def __getitem__(self, index: int) -> Rule[I, O]: ...

    @typing.overload
    def __getitem__(self, index: slice) -> typing.Self: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self._rules[index], fallback=self._fallback)

        return self._rules[index]

    @typing.overload
    def __setitem__(self, index: int, value: Rule[I, O]) -> None: ...

    @typing.overload
    def __setitem__(self, index: slice, value: cabc.Iterable[Rule[I, O]]) -> None: ...

    def __setitem__(self, index, value):
        self._rules[index] = value

    def __delitem__(self, index: int | slice) -> None:
        del self._rules[index]

    def insert(self, index: int, value: Rule[I, O]) -> None:
        self._rules.insert(index, value)
