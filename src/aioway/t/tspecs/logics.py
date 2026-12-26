# Copyright (c) AIoWay Authors - All Rights Reserved

"Logic tspecs: `AndTSpec`, `OrTSpec`, `NotTSpec`, built with `&`, `|`, `~` on `TSpec`s."

import functools
import itertools
import typing

from aioway.t.overrides import has_real

from .tspecs import TSpec

__all__ = ["AndTSpec", "OrTSpec", "NotTSpec", "cnf", "extract", "implies", "equivalent"]


class AndTSpec(TSpec):
    "Valid if valid for all `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, all must pass."

    def __str__(self) -> str:
        return "(" + " & ".join(map(str, self.tspecs)) + ")"

    def is_in(self, obj: typing.Any, /) -> bool:
        return all(tspec.is_in(obj) for tspec in self.tspecs)


class OrTSpec(TSpec):
    "Valid if valid for any of `tspecs`."

    tspecs: tuple[TSpec, ...]
    "The parts, one must pass."

    def __str__(self) -> str:
        return "(" + " | ".join(map(str, self.tspecs)) + ")"

    def is_in(self, obj: typing.Any, /) -> bool:
        return any(tspec.is_in(obj) for tspec in self.tspecs)


class NotTSpec(TSpec):
    "Valid if `tspec` rejects it."

    tspec: TSpec
    "The tspec to invert."

    def __str__(self) -> str:
        return f"~{self.tspec}"

    def is_in(self, obj: typing.Any, /) -> bool:
        # Fake values can't be rejected for sure (value checks pass on fake).
        if not has_real(obj):
            return super().is_in(obj)

        return super().is_in(obj) and not self.tspec.is_in(obj)


# CNF ====


def cnf(tspec: TSpec, /) -> tuple[TSpec, ...]:
    """
    Conjunctive normal form: the parts to `&`, each is an `|`, a `~`, or not a logic tspec.
    E.g. `(a & b) | (a & c)` -> `(a, b | c)`.
    """

    return tuple(_maybe_unpack(*ors) for ors in _cnf_list(tspec))


def extract[T: TSpec](tspec: TSpec, cls: type[T], /) -> T | None:
    "Extract from the `cnf` of `tspec`: the first part that is a `cls`, or `None`."

    return next((part for part in cnf(tspec) if isinstance(part, cls)), None)


def implies(tspec: TSpec, needs: TSpec, /) -> bool:
    "Every clause of `needs` has a clause of `tspec` that is a subset, e.g. `a & b` implies `a | c`."

    return all(
        any(clause <= need for clause in _clauses(tspec)) for need in _clauses(needs)
    )


def equivalent(left: TSpec, right: TSpec, /) -> bool:
    "Both imply each other. Unlike `==`, `a & b` is equivalent to `b & a`."

    return implies(left, right) and implies(right, left)


@functools.lru_cache
def _clauses(tspec: TSpec, /) -> tuple[frozenset[TSpec], ...]:
    "The `cnf`, each `|` as a set, e.g. `a & (b | c)` -> `({a}, {b, c})`."

    return tuple(
        frozenset(part.tspecs if isinstance(part, OrTSpec) else (part,))
        for part in cnf(tspec)
    )


def _maybe_unpack(*tspec: TSpec) -> TSpec:
    if len(tspec) == 1:
        return tspec[0]
    else:
        return OrTSpec(tspec)


def _cnf_list(tspec: TSpec, /) -> list[tuple[TSpec, ...]]:
    """
    Convert a composed tspec into a list of `or` clauses we `and` together.
    """

    match tspec:
        # Merge AND trivially: `(a & (b | c)) & d` = `a & (b | c) & d`
        # This simply applies that to a list.
        case AndTSpec(parts):
            ands = [clause for part in parts for clause in _cnf_list(part)]

        # Distribute OR over AND: `(a & b) | (c & d)` = `(a | c) & (b | c) & (a | d) & (b | d)`.
        # Pick 1 clause from each child and join them, for every combination (so `n^k` clauses).
        case OrTSpec(parts):
            # Convert to `&`s.
            sub_cnfs = [_cnf_list(part) for part in parts]
            explosion = itertools.product(*sub_cnfs)
            ands = [tuple(itertools.chain(*p)) for p in explosion]

        # De Morgan. `~(a & b)` = `~a | ~b`
        case NotTSpec(AndTSpec(parts)):
            return _cnf_list(OrTSpec(tuple(~p for p in parts)))

        # De Morgan. `~(a | b)` = `~a & ~b`
        case NotTSpec(OrTSpec(parts)):
            return _cnf_list(AndTSpec(tuple(~p for p in parts)))

        # `~~a` = `a`
        case NotTSpec(NotTSpec(part)):
            return _cnf_list(part)

        # The default case.
        case _:
            return [(tspec,)]

    # `a | a` is `a`, `a & a` is `a`. Keeps the order.
    order_unique = lambda x: tuple(dict.fromkeys(x))
    uniques = order_unique(order_unique(ors) for ors in ands)

    # `a & (a | b)` is `a`: `{a} < {a, b}`, so drop `(a | b)`.
    return [us for us in uniques if not any(set(other) < set(us) for other in uniques)]
