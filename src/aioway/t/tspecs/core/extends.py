# Copyright (c) AIoWay Authors - All Rights Reserved

"Tspec field values: `Refine` / `Refines` (value facts), `Fields`, `TypeReq`."

import dataclasses as dcls
import enum
import typing

__all__ = [
    "Fields",
    "Refine",
    "Refines",
    "TypeReq",
]


@dcls.dataclass(frozen=True)
class TypeReq:
    "A Python class as a tspec field."

    cls: type


_SIMPLE = bool, int, float, str, enum.Enum
"The only value types a `Refine` field may hold."


@typing.dataclass_transform(frozen_default=True, kw_only_default=True)
class _RefineDclsMixin:
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        _ = dcls.dataclass(frozen=True, kw_only=True)(cls)


# Refine, the tags that compare with `==` ====


class Refine(_RefineDclsMixin):
    """
    Value facts that narrow a tspec, e.g. `AudioRefine(sample_rate=16000)`, a dtype, a range.
    This is the value part of a dependent type (which `TSpec`s are).

    Named after refinement types (`{x: T | P(x)}`: a base type plus a predicate on its values),
    as the tspec is the base type and this is the predicate. Alternatives rejected:
    `Meta` (vague), `Param` (clashes with torch `nn.Parameter`), `Tag` / `Label` (read as
    descriptive, ignored by compare), `Ref` (reads as reference), `Index` (jargon).
    """

    def __post_init__(self) -> None:
        for key, val in vars(self).items():
            if not isinstance(val, _SIMPLE):
                raise TypeError(
                    f"Refine field {key!r} must be a simple type, got {type(val)=}."
                )

    def is_in(self, obj: typing.Any, /) -> bool:
        "If `obj` satisfies the predicate. Default: always."

        return True


@dcls.dataclass(frozen=True)
class Refines:
    "A tspec's refines, at most one per type."

    items: frozendict[type[Refine], Refine] = frozendict()

    def get[R: Refine](self, cls: type[R], /) -> R | None:
        if (result := self.items.get(cls)) is None:
            return None
        else:
            assert isinstance(result, cls), cls
            return result

    def is_in(self, obj: typing.Any, /) -> bool:
        return all(r.is_in(obj) for r in self.items.values())

    @classmethod
    def of(cls, *refines: Refine) -> typing.Self:
        return cls(frozendict({type(r): r for r in refines}))


@dcls.dataclass(frozen=True)
class Fields:
    """
    Named fields, each a `TSpec`.

    This is needed because some types do not know the fields statically.
    """

    items: frozendict[str, typing.Any] = frozendict()
