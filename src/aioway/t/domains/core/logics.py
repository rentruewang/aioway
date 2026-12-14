# Copyright (c) AIoWay Authors - All Rights Reserved

"Logic domains: `AndDomain`, `OrDomain`, `NotDomain`, built with `&`, `|`, `~` on `Domain`s."

import typing
from collections import abc as cabc

from .domains import AnyDomain, Domain, InvalidValueForDomain

__all__ = ["AndDomain", "OrDomain", "NotDomain"]


class AndDomain(Domain):
    "Valid if valid for all `domains`."

    domains: tuple[Domain, ...]
    "The parts, all must pass."

    def __str__(self) -> str:
        return "(" + " & ".join(map(str, self.domains)) + ")"

    def check_type(self, obj: typing.Any, /) -> None:
        for domain in self.domains:
            domain.check_type(obj)

    def check_data(self, obj: typing.Any, /) -> None:
        for domain in self.domains:
            domain.check_data(obj)

    def _is_sub(self, domain: typing.Any, /) -> bool:
        # Under `domain` if any part is (AND is more narrow).
        return any(d.is_sub(domain) for d in self.domains) or super()._is_sub(domain)


class OrDomain(Domain):
    "Valid if valid for any of `domains`."

    domains: tuple[Domain, ...]
    "The parts, one must pass."

    def __str__(self) -> str:
        return "(" + " | ".join(map(str, self.domains)) + ")"

    def check_type(self, obj: typing.Any, /) -> None:
        _any([lambda d=d: d.check_type(obj) for d in self.domains])

    def check_data(self, obj: typing.Any, /) -> None:
        # Type and data must pass on the same part.
        _any([lambda d=d: d.check(obj) for d in self.domains])

    def _is_sub(self, domain: typing.Any, /) -> bool:
        # Under `domain` if every part is (OR is more broad).
        return all(d.is_sub(domain) for d in self.domains) or super()._is_sub(domain)


class NotDomain(Domain):
    "Valid if `domain` rejects it."

    domain: Domain
    "The domain to invert."

    def __str__(self) -> str:
        return f"~{self.domain}"

    def check_data(self, obj: typing.Any, /) -> None:
        # Fake values can't be rejected for sure, so all in `check_data`.
        if obj in self.domain:
            raise InvalidValueForDomain(f"{obj!r} is in {self.domain}")

    def _is_sub(self, domain: typing.Any, /) -> bool:
        # `~a <= ~b` iff `b <= a`.
        if isinstance(domain, NotDomain):
            return domain.domain.is_sub(self.domain)

        return isinstance(domain, AnyDomain)


def _any(checks: cabc.Sequence[cabc.Callable[[], None]]) -> None:
    "Pass if any check passes, else raise all errors."

    errors: list[InvalidValueForDomain] = []
    for check in checks:
        try:
            check()
        except InvalidValueForDomain as e:
            errors.append(e)
        else:
            return

    raise InvalidValueForDomain(f"None passed: {errors}")
