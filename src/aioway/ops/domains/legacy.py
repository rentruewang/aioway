# Copyright (c) AIoWay Authors - All Rights Reserved

"Old domain compare (plain fields compared with `==`). Removed with the old domains."

import typing
from collections import abc as cabc

from .core import (
    AnyDomain,
    Domain,
    Extends,
    InvalidValueForDomain,
    NotNullDomain,
    PureDomain,
)

__all__ = ["LegacyDomainMixin", "StepsDomain", "JointDomain"]


class LegacyDomainMixin:
    "`Domain._is_sub` that also allows plain (non `Extends`) fields, compared with `==`."

    def _is_sub(self, domain: typing.Any, /) -> bool:
        if isinstance(domain, AnyDomain):
            return True

        if type(self) is not type(domain):
            return any(base.is_sub(domain) for base in self._extends_bases())  # type: ignore[attr-defined]

        ours = self.__domain_fields__  # type: ignore[attr-defined]
        theirs = domain.__domain_fields__

        if ours.keys() != theirs.keys():
            return False

        return all(_field_is_covariant(val, theirs[key]) for key, val in ours.items())


def _field_is_covariant(ours, theirs) -> bool:
    "`Extends` fields must be under theirs, other fields must be equal."

    if isinstance(ours, Extends) != isinstance(theirs, Extends):
        raise AssertionError(f"Both must be extends or both not be. {ours=}, {theirs=}")

    if isinstance(ours, Extends):
        return ours.is_sub(theirs)

    return ours == theirs


class StepsDomain(LegacyDomainMixin, NotNullDomain[tuple]):
    """
    An effect tuple, each item in its own domain (may be `UnitDomain`).
    E.g. the output of `GatherOp`.
    """

    domains: tuple[Domain, ...]
    "The domain of each item."

    def __str__(self) -> str:
        return "(" + ", ".join(str(d) for d in self.domains) + ")"

    def check(self, obj, /) -> None:
        super().check(obj)
        self._check_items(obj)

    def _check_items(self, obj, /) -> None:
        if not isinstance(obj, tuple) or len(obj) != len(self.domains):
            raise InvalidValueForDomain(
                f"Expected a tuple of {len(self.domains)}, got {type(obj)=}."
            )

        for domain, item in zip(self.domains, obj):
            domain.check(item)


class JointDomain(LegacyDomainMixin, PureDomain):
    """
    Accepts any of those domain that is valid.
    """

    domains: tuple[Domain, ...]
    "The domains that this `JointDomain` can take."

    def _extends_bases(self) -> cabc.Sequence[Domain]:
        return list(self.domains)

    def __str__(self) -> str:
        return " | ".join(str(d) for d in self.domains)

    def check_type(self, obj):
        invoke = lambda d: d.check_type(obj)
        self._check(invoke)

    def check_data(self, obj):
        invoke = lambda d: d.check_data(obj)
        self._check(invoke)

    def _check(self, invoke: cabc.Callable[[Domain], None]) -> None:
        for domain in self.domains:
            try:
                invoke(domain)
            except InvalidValueForDomain:
                continue
            else:
                return

        raise InvalidValueForDomain(self)
