# Copyright (c) AIoWay Authors - All Rights Reserved

"The utilities for signatures."

import collections
import dataclasses as dcls
import enum
import functools
import inspect
import typing
from collections import abc as cabc

import torch

from aioway._pytrees import MappingKey, PyTreeDictMixin, tree_leaves
from aioway._utils import is_any_type_hint
from aioway.t import TSet
lazy from aioway.ops.domains import Domain

lazy from .rules import SIGN_RULES

__all__ = ["Param", "ParamKind", "Sign", "BoundArgs"]

EMPTY: typing.Any = inspect.Parameter.empty


class ParamKind(enum.Enum):
    "The type checked alternative to `inspect`'s private `.kind` type."

    POSITIONAL_ONLY = enum.auto()
    POSITIONAL_OR_KEYWORD = enum.auto()
    VAR_POSITIONAL = enum.auto()
    KEYWORD_ONLY = enum.auto()
    VAR_KEYWORD = enum.auto()

    def __eq__(self, other) -> bool:
        if isinstance(other, ParamKind):
            return self is other

        # Works with comparing with other `inspect.Parameter` kinds.
        if type(kind := self.to_inspect()) == type(other):
            return kind == other

        # Works with strings.
        if isinstance(other, str):
            return self.name == other.upper()

        return NotImplemented

    def __hash__(self):
        return super().__hash__()

    def to_inspect(self):
        "The matching `inspect.Parameter` kind."

        return getattr(inspect.Parameter, self.name)

    @classmethod
    def from_inspect(cls, kind) -> typing.Self:
        "Convert an `inspect.Parameter` kind to `ParamKind`."

        return cls[kind.name]


@dcls.dataclass(frozen=True)
class Param[A]:
    "Our version of `inspect.Parameter`, annotated with `A` (a type or a domain)."

    name: str
    kind: ParamKind = ParamKind.POSITIONAL_OR_KEYWORD
    _: dcls.KW_ONLY
    default: typing.Any = inspect.Parameter.empty
    annotation: A = EMPTY

    def __post_init__(self) -> None:
        # `inspect` validates the name and kind.
        self.to_inspect()

    def __str__(self) -> str:
        return str(self.to_inspect())

    def __repr__(self) -> str:
        return repr(self.to_inspect())

    def __eq__(self, other) -> bool:
        # Same semantics as `inspect.Parameter`.
        if isinstance(other, Param):
            if type(other) is not type(self):
                return NotImplemented

            # `inspect` may not see the annotations (domains), compare them here.
            if self.annotation != other.annotation:
                return False

            other = other.to_inspect()

        if not isinstance(other, inspect.Parameter):
            return NotImplemented

        return self.to_inspect() == other

    def __hash__(self) -> int:
        return hash(self.to_inspect())

    @property
    def default_is_empty(self) -> bool:
        return self.default is inspect.Parameter.empty

    @property
    def annotation_is_empty(self) -> bool:
        return self.annotation is inspect.Parameter.empty

    @property
    def is_positional_only(self) -> bool:
        return self.kind == ParamKind.POSITIONAL_ONLY

    @property
    def is_keyword_only(self) -> bool:
        return self.kind == ParamKind.KEYWORD_ONLY

    @property
    def is_positional_or_keyword(self) -> bool:
        return self.kind == ParamKind.POSITIONAL_OR_KEYWORD

    @property
    def is_var_positional(self) -> bool:
        return self.kind == ParamKind.VAR_POSITIONAL

    @property
    def is_var_keyword(self) -> bool:
        return self.kind == ParamKind.VAR_KEYWORD

    @property
    def is_any_type(self) -> bool:
        return is_any_type_hint(self.annotation)

    def strip_type(self) -> typing.Self:
        "Strip the type."

        return dcls.replace(self, annotation=inspect.Parameter.empty)

    def to_inspect(self) -> inspect.Parameter:
        "The matching `inspect.Parameter`."

        return self._inspect

    @functools.cached_property
    def _inspect(self) -> inspect.Parameter:
        return inspect.Parameter(
            name=self.name,
            kind=self.kind.to_inspect(),
            default=self.default,
            annotation=self.annotation,
        )

    @classmethod
    def from_inspect(cls, param: inspect.Parameter) -> typing.Self:
        "Convert an `inspect.Parameter`."

        return cls(
            param.name,
            ParamKind.from_inspect(param.kind),
            default=param.default,
            annotation=param.annotation,
        )


class ArgsAnnot(collections.UserDict[str, typing.Any]):
    "The argument annotation should be a mapping of name to type."

    def __eq__(self, other) -> bool:
        if not isinstance(other, ArgsAnnot):
            return NotImplemented

        # Keys should be equal.
        if self.keys() != other.keys():
            return False

        for key in self.keys():
            self_type = self[key]
            other_type = other[key]

            # If either is `typing.Any` or missing or `object`, skip.
            if is_any_type_hint(self_type) or is_any_type_hint(other_type):
                continue

            if self_type != other_type:
                return False

        return True


@dcls.dataclass(frozen=True)
class Sign[A]:
    "Our version of `inspect.Signature`, annotated with `A` (a type or a domain)."

    param_list: tuple[Param[A], ...] = ()
    _: dcls.KW_ONLY
    return_annotation: A = EMPTY

    def __post_init__(self) -> None:
        # `inspect` validates the order, duplicate names and defaults.
        self.to_inspect()

    def __str__(self) -> str:
        return str(self.to_inspect())

    def __repr__(self) -> str:
        return repr(self.to_inspect())

    def __eq__(self, other) -> bool:
        # Same semantics as `inspect.Signature` (keyword-only order is irrelevant).
        if isinstance(other, Sign):
            if type(other) is not type(self):
                return NotImplemented

            # `inspect` may not see the annotations (domains), compare them here.
            if self._annots() != other._annots():
                return False

            other = other.to_inspect()

        if not isinstance(other, inspect.Signature):
            return NotImplemented

        return self.to_inspect() == other

    def __hash__(self) -> int:
        return hash(self.to_inspect())

    def _annots(self) -> tuple[dict[str, A], A]:
        return {p.name: p.annotation for p in self.param_list}, self.return_annotation

    def args_annot(self) -> ArgsAnnot:
        "Get the arguments' annotations."

        return ArgsAnnot(
            {name: param.annotation for name, param in self.params.items()}
        )

    @property
    def params(self) -> dict[str, Param[A]]:
        return {p.name: p for p in self.param_list}

    @property
    def returns_any_type(self) -> bool:
        "Whether or not the return type is defined."
        return is_any_type_hint(self.return_annotation)

    def strip_type(self) -> typing.Self:
        """
        The outline of the signature discards all typing information.
        """

        return type(self)(tuple(p.strip_type() for p in self.param_list))

    def rename(self, /, **names: str) -> typing.Self:
        """
        A copy with parameters renamed, like `dcls.replace`.
        """

        if unknown := names.keys() - self.params.keys():
            raise KeyError(f"Unknown parameters: {unknown}.")

        params = tuple(
            dcls.replace(p, name=names.get(p.name, p.name)) for p in self.param_list
        )
        return dcls.replace(self, param_list=params)

    def bind(self, *args, **kwargs) -> BoundArgs[A]:
        """
        Bind the arguments and return a `BoundArguments`.

        Raises:
            TypeError: if binding failed.
        """

        return self._bound().from_sign(self, *args, **kwargs)

    def apply(self, *args, **kwargs) -> frozendict[str, typing.Any]:
        "Apply the signature on the *args, **kwargs and get the argument dict."

        return self.bind(*args, **kwargs).apply_defaults().arguments

    def drop_first(self) -> typing.Self:
        "Drop the `self` parameter."
        return dcls.replace(self, param_list=self.param_list[1:])

    @property
    def argc(self) -> int:
        return len(self.param_list)

    def to_inspect(self) -> inspect.Signature:
        "Get the `inspect.Signature` representation."
        return self._inspect

    @functools.cached_property
    def _inspect(self) -> inspect.Signature:
        return inspect.Signature(
            [p.to_inspect() for p in self.param_list],
            return_annotation=self.return_annotation,
        )

    @classmethod
    def from_inspect(cls, sign: inspect.Signature) -> typing.Self:
        "Convert an `inspect.Signature`."

        return cls(
            tuple(cls._param().from_inspect(p) for p in sign.parameters.values()),
            return_annotation=sign.return_annotation,
        )

    @classmethod
    def from_callable(cls, func: cabc.Callable) -> typing.Self:
        "Create the signature with `SIGN_RULES`, else `inspect`."

        if (sign := SIGN_RULES(func)) is None:
            return cls.from_inspect(inspect.signature(func))

        return cls(sign.param_list, return_annotation=sign.return_annotation)

    @classmethod
    def from_input_names(cls, names: cabc.Iterable[str]) -> typing.Self:
        "Create the signature from input parameter names."
        return cls(tuple(cls._param()(name) for name in names))

    @classmethod
    def _param(cls) -> type[Param[A]]:
        return Param

    @classmethod
    def _bound(cls) -> type[BoundArgs[A]]:
        return BoundArgs


def _prefix_t(idx: int) -> str:
    return f"t{idx}"


@dcls.dataclass(frozen=True)
class BoundArgs[A](PyTreeDictMixin):
    """
    Our version of `inspect.BoundArguments`.

    The `pyt` children are the bound arguments, keyed by parameter name.
    Order is the signature's, not `arguments`'.
    """

    sign: Sign[A]
    arguments: frozendict[str, typing.Any]
    "The bound arguments, keys are a subset of `sign.params`."

    __iter__ = None
    "Explicitly disallow iteration."

    _PY_TREE_KEY = MappingKey

    def __post_init__(self) -> None:
        if unknown := self.arguments.keys() - self.sign.params.keys():
            raise TypeError(f"Unknown parameters: {sorted(unknown)}.")

    def __repr__(self) -> str:
        return repr(self.to_inspect())

    def __str__(self) -> str:
        return str(self.to_inspect())

    def __eq__(self, other) -> bool:
        if isinstance(other, inspect.BoundArguments):
            other = type(self)(
                self._sign().from_inspect(other.signature), frozendict(other.arguments)
            )

        if isinstance(other, BoundArgs):
            return self.sign == other.sign and self.arguments == other.arguments

        if isinstance(other, dict):
            return self.arguments == other

        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.sign, tuple(self.items())))

    def __len__(self) -> int:
        return len(self.arguments)

    def __getitem__(self, key: int | str) -> typing.Any:
        if isinstance(key, str):
            return self.arguments[key]

        if isinstance(key, int):
            params = self.sign.param_list
            return params[key]

        raise TypeError(f"Only handles ints and strs. Got {type(key)=}.")

    @property
    def param_list(self) -> tuple[Param, ...]:
        return self.sign.param_list

    @property
    def args(self) -> tuple:
        return self.to_inspect().args

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return self.to_inspect().kwargs

    @property
    def tensors(self) -> TSet:
        return self._tensor_list

    @functools.cached_property
    def _tensor_list(self) -> TSet:
        tensors = [
            tensor
            for tensor in tree_leaves(self._tree_dict())
            if isinstance(tensor, torch.Tensor)
        ]
        return TSet(tensors)

    def apply_defaults(self) -> typing.Self:
        bounded = self.to_inspect()
        bounded.apply_defaults()
        return type(self)(self.sign, frozendict(bounded.arguments))

    def keys(self) -> cabc.KeysView[str]:
        return self._tree_dict().keys()

    def values(self) -> cabc.ValuesView[typing.Any]:
        return self._tree_dict().values()

    def items(self) -> cabc.ItemsView[str, typing.Any]:
        return self._tree_dict().items()

    def to_inspect(self) -> inspect.BoundArguments:
        return inspect.BoundArguments(self.sign.to_inspect(), self._tree_dict())

    @property
    @typing.override
    def _tree_context(self) -> Sign[A]:
        return self.sign

    @typing.override
    def _tree_dict(self) -> dict[str, typing.Any]:
        "In signature order."

        args = self.arguments
        return {p.name: args[p.name] for p in self.param_list if p.name in args}

    @classmethod
    def _tree_from_dict(cls, mapping: dict, context):
        assert isinstance(context, Sign)
        assert isinstance(mapping, dict)
        return cls(context, frozendict(mapping))

    @classmethod
    def from_sign(cls, sign: Sign[A], *args, **kwargs) -> typing.Self:
        bounded = sign.to_inspect().bind(*args, **kwargs)
        return cls(sign, frozendict(bounded.arguments))

    @classmethod
    def from_iters(
        cls,
        items: cabc.Iterable[typing.Any],
        /,
        *,
        key_func: cabc.Callable[[int], str] = _prefix_t,
    ) -> typing.Self:
        """
        Bind tensors positionally, to parameters named `t0`, `t1` (by default),
        or you can choose to name them with a `(int) -> str` function.
        """

        tensors = tuple(items)
        names = [key_func(i) for i in range(len(tensors))]
        return cls.from_sign(cls._sign().from_input_names(names), *tensors)

    @classmethod
    def from_dict(cls, mapping: cabc.Mapping[str, typing.Any], /) -> typing.Self:
        "Bind tensors by name, in the order of the mapping."

        return cls.from_sign(cls._sign().from_input_names(mapping.keys()), **mapping)

    @classmethod
    def _sign(cls) -> type[Sign[A]]:
        return Sign


def check_annots(annots: cabc.Iterable[typing.Any], *, domain: bool) -> None:
    "Domains (`domain`) or types (anything else), empty is both."

    for annot in annots:
        if annot is not EMPTY and isinstance(annot, Domain) != domain:
            kind = "a domain" if domain else "a type"
            raise TypeError(f"Expected {kind}, got {annot!r}.")
