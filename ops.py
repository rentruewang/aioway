"""
ops.py: the catalog's ops, and what every method shares (commands are in cmds.py). An op (an expression) is a
thunk, as on main's Op: a frozen dataclass whose positional fields are its inputs (other ops), whose keyword-only
fields are its settings, and whose __call__ takes nothing and evaluates it. Its docstring says what it does, and its
group (the class it subclasses) what kind of thing it is, with the group's type parameters filled in:

    @dataclass(frozen=True)
    class BestOfN(ReduceOp[Path, Path]):  # an expression: best-of-N is a fold, a Path in (and Values), a Path out
        x: Op[Path]                         # inputs: x is ReduceOp's
        scores: Op[Value]
        _: KW_ONLY
        n: int                              # a setting
        def __call__(self) -> Path: ...

    BestOfN(paths, scores, n=16)            # a node of a tree: nothing runs
    BestOfN(paths, scores, n=16)()          # evaluated

An op given as a setting (a chooser, an order, a split: Walk(tree, choose=Greedy())) is a step function: the op that
holds it gives it its inputs, each step.

Ops are lazy: a program is a tree of them. They take
batches (a Container, in memory), build values and change nothing: queries. The interface only: bodies are left to
the implementation (torch, torchrl, your own).

Each group is a protocol: its fields are the inputs every one of its ops has, in its type parameters, and its
__call__ what they give; an op adds the inputs and settings of its own.

OPS · expressions: values in, values out (a batch, a tree, a model as a value), nothing changes
  ConvertOp[A, B]               (x: Op[A]) -> B                  anything in, anything out (mixing a batch)
    ElementwiseOp[A, B]         (x: Op[A]) -> B                  …one example at a time (augmenting, shifting, filling)
    LayerOp[A, B]               (x: Op[A]) -> B                      …a stateful nn.Module: a layer
  ReduceOp[C, A]                (x: Op[C]) -> A                  a set or a sequence to one element, in order
  ScoreOp[P, O]                 (pred: Op[P]) -> O               an element to a scalar: how bad a prediction is
    LossOp[P, T]                (pred: Op[P], target: Op[T]) -> ℝ        …to minimize, differentiable
    MetricOp[P, T]              (pred: Op[P], target: Op[T]) -> ℝ        …to report, never differentiated
  ExtendOp[P, O]                (tree: Op[P]) -> O                  a tree to a tree: how it goes on
  ChooseOp                      (tree: Op[Tree]) -> Tree                   a tree to its next step: a walk's chooser
  SearchOp[O]                   (index: Op[Index]) -> O          what is built on index.search
  WalkOp[T, O]                  (tree: Op[T]) -> O                  a tree to the paths walked in it
  RewriteOp[M, O]               (model: Op[M]) -> O              a model seen another way: no weights of its own
  TrainSetting[A, B]            (x: Op[A]) -> B                  a part of training, given to a TrainCmd
  MiscOp                        (*args) -> Any                   not placed yet: where walks and fills start, a fill's order

A layer (LayerOp) is an expression that is a stateful nn.Module (a data.Model): calling it reads its parameters
and changes nothing; making one allocates them; commands change them in place (train, lora, …). Layer wraps any
torch module, so the catalog lists only the layers torch does not have. Given, CFG and the other rewrites return
models too, but make nothing new. Weights is the subtype of Module whose architecture an op leaves alone.

So BestOfN is a ReduceOp[Path, Path, [Value]] (a Path in and a Path out, given the Values that score it), Network a
LayerOp[Container, Prediction] (a layer: the target's type picks its readout, the first input sizes the rest).

Each method is model-agnostic (any model is an opaque function to it, or it uses none) or model-dependent (it is
a layer, or it opens a model up). The use cases at the end that only read are examples, not listed in the catalog.

    python ops.py                 prints the ops: each group's base class and __call__, each op's class, its
                                  __call__ and its settings (python cmds.py prints the whole catalog)
    python ops.py --explain       with what each one does
    python ops.py --short         one line per op
"""

from __future__ import annotations

import copy
import inspect
import re
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, MISSING, dataclass, fields, is_dataclass
from typing import Any, ClassVar, NoDefault, ParamSpec, TypeVarTuple, get_args, get_origin

import torch
from torch import Tensor, nn

import data
from data import (
    Buffer, Chooser, Codec, Container, Dataset, Dist, Environment, Estimator, Example, Graph, Grid, Holes, Index, Indexed, Model,
    PartialSeq, PartialTree, Path, Prediction, Predictor, Scan, Schedule, Seq, Set, SkModel, Spatial, Splitter, StreamMetric, Subset,
    Temporal, Value, Weights,
)

# ═══ Methods and groups ═══════════════════════════════════════════════════════════════════════════


class Op[T = Any]:
    """A thunk, as on main: what it needs is in its fields; calling it, with nothing, evaluates it."""

    def __call__(self) -> T: ...


class Method:
    """The root of the catalog. A class with a group is a group; a class with a title is a method, registered as it
    is defined: a @dataclass(frozen=True) whose positional fields are its inputs (ops), whose keyword-only fields are
    its settings, and whose __call__ evaluates it."""

    title: ClassVar[str] = ""             # how the catalog prints a method
    state: ClassVar[str] = ""             # what it keeps, when its type carries a state
    side: ClassVar[str] = ""              # "agnostic" or "model"; the group's when empty
    changes: ClassVar[int | None] = None  # an update: which argument of __call__ it changes in place
    function: ClassVar[str] = ""          # a method torch already has: its name there (nothing to call here)
    signature: ClassVar[str] = ""         # such a method's signature, when not its group's form

    group: ClassVar[str] = ""             # a group: its name, its family, its form; about says what it does
    family: ClassVar[str] = ""
    form: ClassVar[str] = ""
    about: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "group" in cls.__dict__:
            _register_group(cls)
        if "title" in cls.__dict__:
            _register_method(cls)
        elif "__call__" in cls.__dict__ and any("group" in k.__dict__ for k in cls.__mro__):
            _check_use(cls)


class Expr(Method, Op[Any], data.Expr):
    """An expression method: a thunk (Op) on batches in memory; it changes nothing and makes nothing new."""


class Intent:
    """What is wanted, not which method: a config of its own class that subclasses the group it stands in for (an
    AugmentImage is a ConvertOp[Grid, Grid]), so it type-checks wherever a method of that group goes, as a call, an
    argument or a setting. Its candidates are the configs it may become; the first is its default. A resolver lowers
    a program's intents to candidates (resolve.py); running one before then is an error."""

    candidates: ClassVar[tuple[Method, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.candidates:
            raise TypeError(f"{cls.__name__}: an intent lists its candidates")
        for c in cls.candidates:
            if not isinstance(c, Expr):
                raise TypeError(f"{cls.__name__}: {type(c).__name__} is not an expression; a command dispatches in its own body")

    def __call__(self) -> Any:
        raise RuntimeError(f"{type(self).__name__} is an intent: lower the program to concrete methods first (resolve.py)")


def settings_of(config: Method) -> dict[str, Any]:
    """A config's settings that differ from their defaults (all of the required ones)."""
    if not is_dataclass(config):
        return {}
    return {f.name: getattr(config, f.name) for f in fields(config) if _differs(getattr(config, f.name), f.default)}


def short(config: Method) -> str:
    """A config with only the settings that differ from their defaults: Beam(k=4), Greedy()."""
    return f"{type(config).__name__}({', '.join(f'{k}={v!r}' for k, v in settings_of(config).items())})"


def _differs(value: Any, default: Any) -> bool:
    if default is MISSING:
        return True
    try:
        return bool(value != default)
    except (RuntimeError, TypeError, ValueError):   # tensors and the like: compare by identity
        return value is not default


# ═══ Registry ═════════════════════════════════════════════════════════════════════════════════════

FAMILIES = {"op": "OPS · values in, values out (a batch, a tree, a model as a value): nothing changes",
            "cmd": "COMMANDS · make new state, change it in place (!), or read a whole dataset",
            "misc": "MISC · not placed in a group yet"}
FRAMEWORKS = {"expr": ("EXPRESSIONS · ops", ["op"]), "stmt": ("STATEMENTS · commands", ["cmd"]), "misc": ("MISC", ["misc"])}

GROUPS: dict[str, list[type[Method]]] = {}   # name → its base classes (its ops, its layers), in the order defined


@dataclass(frozen=True)
class Entry:
    group: str                  # a key of GROUPS, or "phenomenon" / "meta"
    name: str                   # its title
    signature: str              # its type; for "meta", the groups it is about
    state: str                  # what it carries, and what it keeps there ("" when it carries none)
    side: str                   # "agnostic" | "model" | "" (phenomena, meta)
    function: str               # its class here, or torch's name for it
    explanation: str
    cls: type[Method] | None = None
    changes: int | None = None  # an update: which argument it changes in place
    fn: Callable[..., Any] | None = None  # a command: its function
    base: type[Method] | None = None      # a command: its group's base class


ENTRIES: list[Entry] = []
_BY_CLASS: dict[type, Entry] = {}
_BY_FN: dict[Callable[..., Any], Entry] = {}


def _register_group(cls: type[Method]) -> None:
    if cls.family not in FAMILIES:
        raise TypeError(f"{cls.__name__}: unknown family {cls.family!r}")
    GROUPS.setdefault(cls.group, []).append(cls)


def group_class(cls: type) -> type[Method]:
    """The group a method belongs to: the nearest class in its ancestry that declares one."""
    return next(k for k in cls.__mro__ if "group" in k.__dict__)


def _check_use(cls: type[Method]) -> None:
    """A class built on a group without being one of its methods (a use case, at the end of ops.py): it is not registered,
    but an update still returns None."""
    if cls.changes is not None and inspect.signature(cls.__call__).return_annotation not in (None, "None"):
        raise TypeError(f"{cls.__name__}: an update changes its argument in place and returns None")


def _register_method(cls: type[Method]) -> None:
    g = group_class(cls)
    if cls.changes is not None:
        raise TypeError(f"{cls.__name__}: an expression changes nothing")
    if cls.function:                                    # torch's: nothing here to read a signature from
        signature, state = cls.signature or g.form, cls.state
    else:
        ins, out, state_type = _render(cls)
        if (cls.changes is not None) != (out == "None"):
            raise TypeError(f"{cls.__name__}: a statement that changes its argument returns None; one that does not returns a value")
        signature = " × ".join(ins) or "()" if cls.changes is not None else f"{' × '.join(ins) or '()'} → {out}"
        state = f"{state_type} — {cls.state}" if state_type and cls.state else state_type or cls.state
    doc = inspect.getdoc(cls)
    if not doc or doc == inspect.getdoc(g) and cls is not g:
        raise TypeError(f"{cls.__name__}: write what it does in its docstring")
    entry = Entry(g.group, cls.title, signature, state, cls.side or g.side, cls.function or cls.__name__, " ".join(doc.split("\n\n")[0].split()), cls, cls.changes)
    ENTRIES.append(entry)
    _BY_CLASS[cls] = entry


# ── reading a signature ──

COLLAPSE = {"Callable": "fn", "PartialTree": "PartialTree", "PartialSeq": "PartialSeq", "Step": "Step", "dict": "dict",
            "Schedule": "Schedule", "Scan": "Scan"}


def _top_level(args: str) -> list[str]:
    """Split "A, B[C, D], E" at the commas that are not inside brackets."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(args):
        depth += 1 if ch == "[" else -1 if ch == "]" else 0
        if ch == "," and depth == 0:
            out.append(args[start:i].strip())
            start = i + 1
    return out + [args[start:].strip()]


def _short(annotation: str) -> str:
    """A compact type: Container → C, nn.Module → Module, Model[A, B] → Model[A → B], Codec[A, B] → Codec[A ⇄ B],
    and Callable[...], PartialTree[...] and the like without their arguments."""
    s = re.sub(r"\b(?:data|torch|typing|nn)\.", "", annotation.replace("nn.Module", "Module"))
    out, i = "", 0
    while i < len(s):
        m = re.match(r"(\w+)\[", s[i:])
        if m and m.group(1) in (*COLLAPSE, "Model", "Codec") and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
            depth, j = 0, i + len(m.group(1))
            while True:
                depth += 1 if s[j] == "[" else -1 if s[j] == "]" else 0
                j += 1
                if depth == 0:
                    break
            name = m.group(1)
            if name in ("Model", "Codec"):
                a, b = (_short(x) for x in _top_level(s[i + len(name) + 1 : j - 1]))
                out += f"{name}[{a} {'→' if name == 'Model' else '⇄'} {b}]"
            else:
                out += COLLAPSE[name]
            i = j
        else:
            out, i = out + s[i], i + 1
    return re.sub(r"\bContainer\b", "C", out.replace("[Any]", ""))


def _type_text(t: Any) -> str:
    """A type parameter as written: a class by its name, a generic by its repr without module prefixes."""
    return t.__name__ if isinstance(t, type) and not get_args(t) else re.sub(r"\b(?:data|torch|typing|builtins|collections\.abc)\.", "", repr(t))


def _inputs(cls: type) -> list[Any]:
    """An op's inputs: its positional fields (its settings are keyword-only)."""
    return [f for f in fields(cls) if not f.kw_only] if is_dataclass(cls) else []


def _unwrap(annotation: str) -> str:
    """Op[Path] → Path, tuple[Op[T], ...] → T…, Op[P] | None → P: what an input gives."""
    a = str(annotation)
    star = a.startswith("tuple[Op[")
    a = a.removeprefix("tuple[").removesuffix(", ...]") if star else a
    a = a.removesuffix(" | None")
    if a.startswith("Op[") and a.endswith("]"):
        a = a[3:-1]
    return a + ("…" if star else "")


def _render(cls: type[Method]) -> tuple[list[str], str, str]:
    """(inputs, output, state type) of an op: what its required inputs give → what calling it gives, the group's type
    parameters shown as the method fills them in."""
    g = group_class(cls)
    bounds = {t.__name__: _type_text(a) for t, a in zip(getattr(g, "__type_params__", ()), _parameters(cls, g))}

    def short(annotation: Any) -> str:
        return _short(re.sub(r"\b\w+\b", lambda m: bounds.get(m.group(), m.group()), str(annotation)))

    required = [f for f in _inputs(cls) if f.default is MISSING and f.default_factory is MISSING]
    return [short(_unwrap(f.type)) for f in required], short(inspect.signature(cls.__call__).return_annotation), ""


def _parameters(cls: type, base: type) -> tuple[Any, ...]:
    """The type parameters cls gives base: (Path, Path) for BestOfN(ReduceOp[Path, Path]); () when it gives none."""
    for k in cls.__mro__:
        for b in k.__dict__.get("__orig_bases__", ()):
            if get_origin(b) is base:
                return get_args(b)
    return ()


def group_parameters(cls: type) -> tuple[Any, ...]:
    """The type parameters a method gives its group: (Path, Path, (Value,)) for Best; () for a group that has none."""
    return _parameters(cls, group_class(cls))


def entry_of(f: Any) -> Entry | None:
    """The entry of a method: its class, a config of it, or a command's function."""
    if inspect.isfunction(f):
        return _BY_FN.get(f)
    return _BY_CLASS.get(f if isinstance(f, type) else type(f))


def phenomenon(name: str, explanation: str) -> None:
    ENTRIES.append(Entry("phenomenon", name, "", "", "", "", explanation))


def meta(name: str, groups: tuple[type[Method], ...], explanation: str) -> None:
    ENTRIES.append(Entry("meta", name, ", ".join(g.group for g in groups), "", "", "", explanation))


# ═══ Op groups ════════════════════════════════════════════════════════════════════════════════════
# An op is an expression, a thunk: values in, values out (a batch, a tree, a model as a value), nothing changed. Each
# group is a protocol: its fields are the inputs all its ops have, in its type parameters (ReduceOp[C, A]: x: Op[C]),
# and its __call__ what they give (an A). An op adds inputs of its own: BestOfN, a ReduceOp[Path, Path], has x: Op[Path]
# and scores: Op[Value].


class ConvertOp[A, B](Expr):
    """A → B, anything in, anything out: what no narrower op says, such as mixing the examples of a batch or changing
    the container. ElementwiseOp (one example at a time) and LayerOp (a stateful module) are narrower kinds."""
    group, family, form, side = "convert", "op", "A → B", "agnostic"

    x: Op[A]

    def __call__(self) -> B: ...


class ElementwiseOp[A, B](ConvertOp[A, B]):
    """A ConvertOp on one example at a time: output example i is made from input example i alone, reading no other
    example of the batch (an augmentation, a shift, a mask, filling holes, a scan along one trajectory)."""
    group, family, form, side = "elementwise", "op", "example → example", "agnostic"

    x: Op[A]

    def __call__(self) -> B: ...


class LayerOp[A, B](ConvertOp[A, B]):
    """A layer: an expression that is a stateful nn.Module, (input) → output, its parameters its state. Making one
    allocates them (sizes it is not given are read from its first input, as torch's lazy modules do); calling it
    reads them; commands change them (TrainCmd, DeployCmd). Layer wraps any torch module; the methods below are the
    layers torch does not have."""
    group, family, form, side = "layer", "op", "A → B (an nn.Module)", "model"

    x: Op[A]

    def __call__(self) -> B: ...


class ReduceOp[C, A](Expr):
    """Reduce a set or a sequence C to one element A, in order (left to right, as functools.reduce)."""
    group, family, form, side = "reduce", "op", "Set / Seq → element", "agnostic"

    x: Op[C]

    def __call__(self) -> A: ...


class ScoreOp[P, O = Tensor](Expr):
    """How bad a prediction P is (against R: a target, a weight): every loss, every surrogate objective, every metric.
    O is a number to minimize (a Tensor), or one per example (a Value)."""
    group, family, form, side = "score", "op", "element → scalar", "agnostic"

    pred: Op[P]

    def __call__(self) -> O: ...


class LossOp[P, T = Container](ScoreOp[P, Tensor]):
    """A loss: how far a prediction is from its target, (input, target) → a number to minimize, differentiable."""
    group, family, form, side = "loss", "op", "(input, target) → ℝ", "agnostic"

    pred: Op[P]
    target: Op[T]

    def __call__(self) -> Tensor: ...


class MetricOp[P, T = Container](ScoreOp[P, Tensor]):
    """A metric: how good a prediction is against its target, (input, target) → a number, reported and selected on,
    never differentiated (a loss stands in for it in training)."""
    group, family, form, side = "metric", "op", "(input, target) → ℝ", "agnostic"

    pred: Op[P]
    target: Op[T]

    def __call__(self) -> Tensor: ...


class ExtendOp[P, O = P](Expr):
    """How a partial container P goes on: its options, its model, what its nodes keep. A P in, a P out (an unroll:
    the list it stands for)."""
    group, family, form, side = "extend", "op", "Tree → Tree", "agnostic"

    tree: Op[P]

    def __call__(self) -> O: ...


class ChooseOp(Expr):
    """A walk's step: from the tree expanded so far, the next (which edges to follow, which leaves to keep)."""
    group, family, form, side = "choose", "op", "Tree → next", "agnostic"

    tree: Op[PartialTree[Any, Any]]

    def __call__(self) -> PartialTree[Any, Any]: ...


class SearchOp[O](Expr):
    """What is built on looking up an index (index.search): the k elements nearest each query, put to use as an O."""
    group, family, form, side = "search", "op", "Index × element → Set", "agnostic"

    index: Op[Index]

    def __call__(self) -> O: ...


class WalkOp[T = PartialTree[Any, Any], O = Path](Expr):
    """Grow a tree and read the paths it walked: one path, a batch of them (beam search, n per root), or walks of a
    live policy in an environment."""
    group, family, form, side = "walk", "op", "Tree → Path", "agnostic"

    tree: Op[T]

    def __call__(self) -> O: ...


class RewriteOp[M, O = M](Expr):
    """A model M seen another way: a view that reads its parameters and adds none (observe, patch, steer, compile),
    or a model built from it (a condition fixed, guidance). M stays as it was."""
    group, family, form, side = "rewrite", "op", "Model → Model′", "agnostic"

    model: Op[M]

    def __call__(self) -> O: ...


class TrainSetting[A, B](Expr):
    """A part of training that TrainCmd carries from step to step: an optimizer, a learning-rate schedule, parameter
    groups, a gradient-free update. A value, given to TrainCmd as a setting."""
    group, family, form, side = "train setting", "op", "a setting of TrainCmd", "agnostic"

    x: Op[A]

    def __call__(self) -> B: ...


# ═══ Misc: not placed yet ═════════════════════════════════════════════════════════════════════════


class MiscOp(Expr):
    """An op not placed in a group yet."""
    group, family, form, side = "misc", "misc", "not placed yet", "agnostic"

    def __call__(self) -> Any: ...


class Start[P](MiscOp):
    """A partial container P to grow, from R: a tree for a walk, holes for a fill."""

    def __call__(self) -> P: ...


class Order(MiscOp):
    """Which holes a fill fills next, and how far: a fill's schedule, from the holes and the model's prediction."""

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    def __call__(self) -> Holes[Any]: ...


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# OPS (expressions) · values in, values out: nothing changes
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# ═══ Changing the container: ConvertOp, and ElementwiseOp one example at a time ═══════════════════


@dataclass(frozen=True)
class Patchify(ElementwiseOp[Grid, Grid]):
    """An image → a coarser grid of p×p patches, each one element (a reshape); a linear map after it is a patch
    embedding."""
    title = "Patching"
    x: Op[Grid]
    _: KW_ONLY
    size: int

    def __call__(self) -> Grid: ...


@dataclass(frozen=True)
class Flatten(ElementwiseOp[Grid, Seq]):
    """A grid → a sequence in raster order: the lattice is forgotten, learned positions say where each element was."""
    title = "Flattening"

    x: Op[Grid]

    def __call__(self) -> Seq: ...


@dataclass(frozen=True)
class Concat(ConvertOp[Seq, Seq]):
    """Several sequences of the same width as one (image patches, then caption tokens): one network reads them all."""
    title = "Multimodal sequence"

    parts: tuple[Op[Seq], ...] = ()

    def __call__(self) -> Seq: ...


@dataclass(frozen=True)
class RandomFlip(ElementwiseOp[Grid, Grid]):
    """Mirror each image with probability p: its elements move, none changes."""
    title = "Data augmentation: random flip"
    x: Op[Grid]
    _: KW_ONLY
    p: float = 0.5

    def __call__(self) -> Grid: ...


@dataclass(frozen=True)
class RandomCrop(ElementwiseOp[Grid, Grid]):
    """Pad, and cut back at a random offset: a random translation."""
    title = "Data augmentation: random crop"
    x: Op[Grid]
    _: KW_ONLY
    padding: int = 2

    def __call__(self) -> Grid: ...


@dataclass(frozen=True)
class Transitions(ConvertOp[Path, Value]):
    """The steps of walked paths as a set of transitions (state, action, reward, next state, done, and the action's
    log-probability), their order dropped: what a replay buffer holds and RL losses read."""
    title = "Experience (transitions)"

    x: Op[Path]
    returns: Op[Seq] | None = None

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class PathTo(ConvertOp[PartialTree[Any, Any], Path]):
    """The steps from the root to a leaf of a tree's known part: the result of a walk."""
    title = "A path from a tree"

    x: Op[PartialTree[Any, Any]]
    leaf: Op[Tensor]

    def __call__(self) -> Path: ...


@dataclass(frozen=True)
class FewShot(ElementwiseOp[Seq, Seq]):
    """Solved examples, then the query, as one prompt: the model adapts by reading them."""
    title = "In-context learning (few-shot prompts)"
    function, signature = "Concat", "Seq… → Seq"


# ═══ ElementwiseOp[A, B]: example → example ═════════════════════════════════════════════


@dataclass(frozen=True)
class RoPE(ElementwiseOp[Tensor, Tensor]):
    """Rotate pairs of query and key features by angles proportional to the position, so that attention depends only
    on relative offsets."""
    title = "Positional encoding: rotary (RoPE)"

    x: Op[Tensor]
    positions: Op[Tensor]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class VectorQuantize(ElementwiseOp[Container, Container]):
    """Each element → the id of its nearest codebook entry (real → classes), with a straight-through gradient."""
    title = "Vector quantization"

    x: Op[Container]
    codebook: Op[Tensor]

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class StraightThrough(ElementwiseOp[Tensor, Tensor]):
    """Forward the hard value, backpropagate through the soft one: a gradient for a choice that has none."""
    title = "Straight-through estimator"
    side = "agnostic"

    x: Op[Tensor]
    soft: Op[Tensor]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Condition(ElementwiseOp[Container, Container]):
    """Attach a label to every element (its one-hot vector next to each element's values; a none label for guidance)."""
    title = "Conditioning"
    side = "agnostic"

    x: Op[Container]
    label: Op[Value]

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class ColorJitter(ElementwiseOp[Grid, Grid]):
    """Scale each image's brightness and contrast by random factors."""
    title = "Data augmentation: color jitter"
    side = "agnostic"
    x: Op[Grid]
    _: KW_ONLY
    strength: float = 0.2

    def __call__(self) -> Grid: ...


@dataclass(frozen=True)
class GaussianNoise(ElementwiseOp[Container, Container]):
    """x + σ·ε at every element."""
    title = "Data augmentation: additive noise"
    side = "agnostic"
    x: Op[Container]
    _: KW_ONLY
    sigma: float = 0.05

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class LabelSmoothing(ElementwiseOp[Value, Value]):
    """A class → a distribution over classes, (1 − ε)·one_hot + ε / n: never pushed to infinite confidence."""
    title = "Label smoothing"
    side = "agnostic"
    x: Op[Value]
    _: KW_ONLY
    eps: float = 0.1

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class Attribution(ElementwiseOp[Container, Container]):
    """How much each input element pushed the output: the input times the output's gradient, on any differentiable
    model."""
    title = "Attribution (input × gradient)"
    side = "agnostic"

    x: Op[Container]
    model: Op[Predictor]

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class Chinchilla(MiscOp):
    """A compute budget → (parameters, tokens): C ≈ 6·N·D with D ≈ 20 tokens per parameter."""
    title = "Compute-optimal allocation (Chinchilla)"
    side = "agnostic"

    compute: Op[float]

    def __call__(self) -> tuple[float, float]: ...


# ═══ ConvertOp: examples that read each other (mixing a batch) ════════════════════════════════════


@dataclass(frozen=True)
class Mixup(ConvertOp[tuple[Container, Value], tuple[Container, Value]]):
    """Each example blended with a random partner of the batch, labels by the same λ: the batch as a Set, paired at
    random."""
    title = "Data augmentation: mixup"
    side = "agnostic"
    x: Op[tuple[Container, Value]]
    _: KW_ONLY
    alpha: float = 0.2

    def __call__(self) -> tuple[Container, Value]: ...


@dataclass(frozen=True)
class Cutmix(ConvertOp[tuple[Grid, Value], tuple[Grid, Value]]):
    """A random box pasted from a partner image; the labels mix by its area."""
    title = "Data augmentation: cutmix"
    side = "agnostic"

    x: Op[tuple[Grid, Value]]

    def __call__(self) -> tuple[Grid, Value]: ...


@dataclass(frozen=True)
class MeanBaseline(ConvertOp[Value, Value]):
    """Each return minus the batch's mean: an advantage with less variance and no bias."""
    title = "Baseline: the batch mean"
    side = "agnostic"

    x: Op[Value]

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class GroupAdvantage(ConvertOp[Value, Value]):
    """Each reward standardized within its group of n samples from one prompt: an advantage without a critic."""
    title = "GRPO (group-relative advantages)"
    side = "agnostic"
    x: Op[Value]
    _: KW_ONLY
    n: int

    def __call__(self) -> Value: ...


# ═══ Keeping and dropping: ConvertOp (examples), ElementwiseOp (positions) ════════════════════════


@dataclass(frozen=True)
class QualityFilter(ConvertOp[Container, Container]):
    """Keep the examples of a batch scoring above a threshold (a classifier's, a verifier's, a perplexity). Keeping
    the best fraction needs every batch: keep_best."""
    title = "Data filtering"
    x: Op[Container]
    scores: Op[Value]
    _: KW_ONLY
    threshold: float

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class TokenDropout(ElementwiseOp[Seq, Seq]):
    """Drop a random fraction of the positions; the rest keep their order."""
    title = "Data augmentation: token dropout"
    x: Op[Seq]
    _: KW_ONLY
    p: float = 0.1

    def __call__(self) -> Seq: ...


# ═══ ReduceOp[C, A]: Set / Seq → element; TrainSetting: parameter groups ════════════════


@dataclass(frozen=True)
class DecayGroups(TrainSetting[nn.Module, list[dict[str, Any]]]):
    """The parameters to decay (the weight matrices) apart from the rest (norms, biases, embeddings)."""
    title = "Weight decay (parameter groups)"
    x: Op[nn.Module]
    _: KW_ONLY
    weight_decay: float = 0.1

    def __call__(self) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class MuP(TrainSetting[nn.Module, list[dict[str, Any]]]):
    """Hidden matrices reweighted by base_width / width, so a learning rate tuned narrow carries over wide."""
    title = "Parameterization (μP)"
    x: Op[nn.Module]
    _: KW_ONLY
    width: int
    base_width: int

    def __call__(self) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class DiscountedReturn(ReduceOp[Path, Value]):
    """Σ γ^t·r_t along each path: what RL maximizes. A walk can't be differentiated through, so its gradient comes
    from scoring the path (reinforce)."""
    title = "Expected return (the RL objective)"
    x: Op[Path]
    _: KW_ONLY
    gamma: float = 1.0

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class BestOfN(ReduceOp[Path, Path]):
    """The best-scoring of each group of n paths (scored by a verifier or a reward model)."""
    title = "Best-of-N with a verifier"
    x: Op[Path]
    scores: Op[Value]
    _: KW_ONLY
    n: int

    def __call__(self) -> Path: ...


@dataclass(frozen=True)
class MajorityVote(ReduceOp[Value, Value]):
    """The most frequent answer of each group of n samples."""
    title = "Self-consistency (majority vote)"
    x: Op[Value]
    _: KW_ONLY
    n: int

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class ScalingLaw(ReduceOp[Seq, tuple[float, float]]):
    """loss ≈ a·size^(−b), fitted on the logs."""
    title = "Scaling laws (power-law fit)"

    x: Op[Seq]
    losses: Op[Seq]

    def __call__(self) -> tuple[float, float]: ...


# ═══ Scans (init, step): TrainSetting, ScoreOp, ElementwiseOp along one trajectory ════════════════


@dataclass(frozen=True)
class Optimizer(TrainSetting[Seq, Seq]):
    """Gradients in, updates out: SGD carries nothing, momentum a velocity, Adam two moments, Muon orthogonalizes.
    A setting of train, which carries its state from step to step."""
    title = "Optimizers (SGD, momentum, Adam, Muon)"
    state = "the moments of every parameter"
    kind: str = "adamw"
    lr: float = 3e-4

    def init(self) -> Tensor: ...

    def step(self, state: Tensor, grad: Tensor, /) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class WarmupCosine(TrainSetting[Seq, Seq]):
    """A learning rate for each step: linear warmup, then cosine decay. A setting of train."""
    title = "Learning-rate schedules"
    state = "the step count"
    warmup: int
    total: int

    def init(self) -> int: ...

    def step(self, state: int, t: int, /) -> tuple[int, float]: ...


@dataclass(frozen=True)
class Lagrangian(ScoreOp[Seq, Seq]):
    """(loss f, constraint g) in, f + λ·(g − c) out; λ rises while the constraint is violated (dual ascent)."""
    title = "Constrained objectives (Lagrangian)"
    state = "the multiplier λ ≥ 0"
    lr: float = 0.1

    def init(self) -> float: ...

    def step(self, state: float, losses: tuple[Tensor, Tensor], /) -> tuple[float, Tensor]: ...


@dataclass(frozen=True)
class ReturnsToGo(ElementwiseOp[Seq, Seq]):
    """G_t = r_t + γ·G_{t+1}: what each step led to, scanned from the end."""
    title = "Returns-to-go"
    state = "the return from here on"
    reverse = True
    gamma: float = 1.0

    def init(self) -> Tensor: ...

    def step(self, state: Tensor, reward: Tensor, /) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class Negamax(ElementwiseOp[Seq, Seq]):
    """One policy plays both sides; each move's return is the outcome for whoever made it: G_t = r_t − G_{t+1}."""
    title = "Self-play"
    state = "the outcome for the player to move"
    reverse = True

    def init(self) -> Tensor: ...

    def step(self, state: Tensor, reward: Tensor, /) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class GAE(ElementwiseOp[Seq, Seq]):
    """A critic's TD errors r + γV(s′) − V(s), averaged backward with weights (γλ)^k; each element a (reward, value)."""
    title = "Value functions, Bellman, GAE"
    state = "the advantage from here on"
    reverse = True
    gamma: float = 0.99
    lmbda: float = 0.95

    def init(self) -> Tensor: ...

    def step(self, state: Tensor, reward_value: tuple[Tensor, Tensor], /) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class ParallelScan(ElementwiseOp[Seq, Seq]):
    """s_t = a_t·s_{t−1} + b_t for every t at once, in logarithmic depth: how a recurrence trains in parallel."""
    title = "Parallel scan"
    function = "torch.cumsum"


# ═══ Setting up a task: ElementwiseOp (a shift, elements hidden or noised) ════════════════════════






@dataclass(frozen=True)
class NextToken(ElementwiseOp[Temporal, Example]):
    """Each element is predicted from the ones before it (a causal Temporal): the target at i is the element at i + 1."""
    title = "Self-supervised: next-token prediction"

    x: Op[Temporal]

    def __call__(self) -> Example: ...


@dataclass(frozen=True)
class Mask(ElementwiseOp[Container, Example]):
    """Random elements at level 1 ([MASK] for classes, 0 for real values): 15% is BERT, 75% MAE, a random ratio per
    example MaskGIT and masked diffusion."""
    title = "Self-supervised: masked prediction (BERT, MAE, MaskGIT)"
    x: Op[Container]
    _: KW_ONLY
    ratio: float | None = None

    def __call__(self) -> Example: ...


@dataclass(frozen=True)
class Noise(ElementwiseOp[Container, Example]):
    """Every element at one random level t (x_t = (1 − t)·x + t·ε): the target is the velocity, the noise or the
    clean data, rescalings of one another."""
    title = "Diffusion / score matching / flow matching"

    x: Op[Container]

    def __call__(self) -> Example: ...


@dataclass(frozen=True)
class DiffusionForcing(ElementwiseOp[Temporal, Example]):
    """A random level for each element: next-token prediction and diffusion are its two extremes."""
    title = "Diffusion forcing"

    x: Op[Temporal]

    def __call__(self) -> Example: ...


@dataclass(frozen=True)
class NextFrame(ElementwiseOp[Temporal[Grid], Example]):
    """The frames up to t as the input, the frames from t + 1 as the target: shift, on the frames of a video."""
    title = "Self-supervised: future-frame prediction"

    x: Op[Temporal[Grid]]

    def __call__(self) -> Example: ...


@dataclass(frozen=True)
class Reconstruction(ElementwiseOp[Container, Example]):
    """Nothing hidden; the target is the input itself, so the model's bottleneck is what makes it hard."""
    title = "Reconstruction (autoencoder)"

    x: Op[Container]

    def __call__(self) -> Example: ...





@dataclass(frozen=True)
class SFT(ElementwiseOp[Temporal, Example]):
    """shift, with only the response as targets: the prompt is read, never predicted."""
    title = "Instruction tuning / SFT"
    x: Op[Temporal]
    _: KW_ONLY
    prompt_len: int

    def __call__(self) -> Example: ...






# ═══ ScoreOp[P, O = Tensor]: element → scalar ═══════════════════════════════════════════


@dataclass(frozen=True)
class Objective(ScoreOp[nn.Module, Tensor]):
    """The loss of a model on a batch: split it into an Example with a data op (NextToken, Mask, Noise, …), predict
    from the input, score with the loss the target picks. With no split, the batch is (input, target) already."""
    title = "Objective (a split, then its loss)"
    pred: Op[nn.Module]
    batch: tuple[Op[Any], ...] = ()
    _: KW_ONLY
    split: Callable[..., Example] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Loss(LossOp[Prediction]):
    """−log p(target), chosen by what the target holds: classes → cross-entropy · bits → BCE · real → squared error ·
    distribution → KL · record → the sum of its fields' losses."""
    title = "Loss = negative log-likelihood of the target"

    pred: Op[Prediction]
    target: Op[Container]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class CrossEntropy(LossOp[Tensor]):
    """Classes, or a distribution over them (soft labels)."""
    title = "Cross-entropy"

    pred: Op[Tensor]
    target: Op[Container]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class BinaryCrossEntropy(LossOp[Tensor]):
    """Bits."""
    title = "Binary cross-entropy"

    pred: Op[Tensor]
    target: Op[Container]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Hinge(LossOp[Tensor, Value]):
    """max(0, margin − y·f(x)) for labels ±1 (for classes: the margin over the best wrong class): a support vector
    machine is a linear layer trained with it (on RandomFourierFeatures for a kernel SVM)."""
    title = "Hinge loss (SVM)"
    pred: Op[Tensor]
    target: Op[Value]
    weight: Op[Tensor] | None = None
    _: KW_ONLY
    margin: float = 1.0

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class MSE(LossOp[Tensor]):
    """Real values: a unit Gaussian's negative log-likelihood, up to a constant."""
    title = "Squared error"

    pred: Op[Tensor]
    target: Op[Container]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class KL(LossOp[Dist, Dist]):
    """A distribution against a reference (a prior, a reference policy)."""
    title = "KL divergence"

    pred: Op[Dist]
    target: Op[Dist]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class MultiTaskLoss(LossOp[Prediction]):
    """A record: one loss per field, each chosen by what the field holds, summed."""
    title = "Multi-task training"

    pred: Op[Prediction]
    target: Op[Container]
    weight: Op[Tensor] | None = None

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class LogProb(ScoreOp[Prediction, Value]):
    """log p(x) for each element under a prediction, unreduced: what losses and estimators are built from."""
    title = "Log-probability"

    pred: Op[Prediction]
    x: Op[Container]

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class PathLogProb(ScoreOp[PartialTree[Any, Any], Value]):
    """Σ log options(node)(edge) along a path; on the data's own path, −1/length of it is the next-token loss."""
    title = "Teacher forcing (the log-probability of a path)"

    pred: Op[PartialTree[Any, Any]]
    path: Op[Path]

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class SequenceLogProb(ScoreOp[Predictor, Value]):
    """log p(x[start:] | the rest before it), per sequence: teacher forcing on whole sequences, in one pass."""
    title = "Sequence log-probability"
    pred: Op[Predictor]
    x: Op[Temporal]
    _: KW_ONLY
    start: int = 1

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class InfoNCE(LossOp[Value, Value]):
    """Which b goes with each a, among the batch: cross-entropy over similarities, the matching pair as the class."""
    title = "Contrastive (InfoNCE / CLIP)"
    pred: Op[Value]
    target: Op[Value]
    _: KW_ONLY
    temperature: float = 0.07

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class BradleyTerry(LossOp[Value, Value]):
    """−log σ(r(chosen) − r(rejected)): the likelihood that the preferred answer wins."""
    title = "Reward models (Bradley–Terry)"

    pred: Op[Value]
    target: Op[Value]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class DPO(ScoreOp[nn.Module, Tensor]):
    """The loss of (policy, chosen, rejected): Bradley–Terry on β·(the policy's log-ratio to the reference, chosen
    minus rejected). Preferences as classification: no reward model, no walk."""
    title = "Preferences (DPO)"
    pred: Op[nn.Module]
    batch: tuple[Op[Any], ...] = ()
    _: KW_ONLY
    reference: Predictor
    beta: float = 0.1

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class KLPenalty(ScoreOp[Value, Value]):
    """The reward, minus how far the policy has moved from a reference: use it as the return."""
    title = "KL-regularized reward (RLHF)"
    pred: Op[Value]
    log_prob: Op[Value]
    ref_log_prob: Op[Value]
    _: KW_ONLY
    beta: float = 0.1

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class ELBO(ScoreOp[Model[Container, Dist], Tensor]):
    """The reconstruction from a latent drawn from the posterior (rsample: reparameterization), plus KL(posterior ‖ prior)."""
    title = "VAE (evidence lower bound)"

    pred: Op[Model[Container, Dist]]
    decoder: Op[Model[Tensor, Prediction]]
    x: Op[Container]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class GAN(ScoreOp[Model[Tensor, Container], tuple[Tensor, Tensor]]):
    """The discriminator tells real from generated; the generator wants its samples called real. Two scores, for two
    players (alternate their steps)."""
    title = "GAN (two players)"

    pred: Op[Model[Tensor, Container]]
    discriminator: Op[Predictor]
    real: Op[Container]
    z: Op[Tensor]

    def __call__(self) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class FlowLogProb(ScoreOp[Container, Value]):
    """The exact log-likelihood through invertible maps (change of variables)."""
    title = "Normalizing flows"
    side = "model"

    pred: Op[Container]
    transforms: Op[list[Any]]

    def __call__(self) -> Value: ...


@dataclass(frozen=True)
class Reinforce(ScoreOp[Path, Tensor]):
    """−E[log p(path)·A]: a walked path's log-probability, weighted by how much better than usual it went."""
    title = "Policy gradients (REINFORCE)"

    pred: Op[Path]
    advantage: Op[Value]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class PPO(ScoreOp[Value, Tensor]):
    """The policy gradient with the ratio π / π_old clipped: it stops pushing once the policy has moved far."""
    title = "PPO clipped surrogate"
    pred: Op[Value]
    old_log_prob: Op[Value]
    advantage: Op[Value]
    _: KW_ONLY
    clip: float = 0.2

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Pathwise(ScoreOp[Dist, Tensor]):
    """−E[Q(a)] with a = rsample(): differentiated through the sample into a learned critic (DDPG, SAC)."""
    title = "Pathwise estimator (through a critic)"

    pred: Op[Dist]
    critic: Op[Model[Tensor, Tensor]]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class EntropyBonus(ScoreOp[Dist]):
    """−α·H(options): keeps the policy exploring."""
    title = "Maximum-entropy RL (entropy bonus)"
    pred: Op[Dist]
    _: KW_ONLY
    alpha: float = 0.01

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class MAML(ScoreOp[nn.Module, Tensor]):
    """Bilevel: the query loss of the weights after an inner step (an unroll) on the support set, differentiated through."""
    title = "Meta-learning (MAML)"

    pred: Op[nn.Module]
    support: Op[Container]
    query: Op[Container]
    _: KW_ONLY
    objective: Callable[..., Tensor]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Accuracy(MetricOp[Tensor]):
    """Reported and selected on, never differentiated: a loss stands in for it in training."""
    title = "Metrics (accuracy)"

    pred: Op[Tensor]
    target: Op[Container]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class RetrievalAccuracy(MetricOp[Value, Value]):
    """How often each a is closest to its own b among the batch (matching images to captions)."""
    title = "Retrieval accuracy"

    pred: Op[Value]
    target: Op[Value]

    def __call__(self) -> Tensor: ...


@dataclass(frozen=True)
class Grad(ScoreOp[Tensor, Tensor]):
    """The gradient of any score."""
    title = "Backpropagation / autodiff"
    function, signature = "torch.autograd", "ℝ → ∇"


# ═══ MiscOp: where a walk or a fill starts ════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Blank(Start[Holes[Container]]):
    """Every element unknown: all [MASK] for classes, pure noise for real values."""
    title = "Blank (where generation starts)"

    like: Op[Container]

    def __call__(self) -> Holes[Container]: ...


@dataclass(frozen=True)
class LMTree(Start[PartialTree[Temporal, Tensor]]):
    """A node is a sequence (Holes: known up to its end), its options the next-token distribution, an edge appends."""
    title = "An LM as a tree"

    model: Op[Predictor]
    prompt: Op[Temporal]

    def __call__(self) -> PartialTree[Temporal, Tensor]: ...


@dataclass(frozen=True)
class EnvTree(Start[PartialTree[Any, Tensor]]):
    """A node is a state, its options the policy's actions (uniform with none), an edge leads where the environment
    steps to, with a reward and whether it ended."""
    title = "MDP (an environment as a tree)"

    env: Op[Environment]
    policy: Op[Predictor] | None = None

    def __call__(self) -> PartialTree[Any, Tensor]: ...


# ═══ ElementwiseOp: Fill; MiscOp: its order ═══════════════════════════════════════════════════════


@dataclass(frozen=True)
class Fill(ElementwiseOp[Holes[Any], Container]):
    """Repeatedly predict the holes and lower their levels as the order decides (generation, inpainting,
    denoising), until every level is 0. With levels in (0, 1), what the model predicts is the flow back to the data.
    steps is how many predictions. Holes are a sequence of masks and one of elements: a sequence in, a sequence out."""
    title = "Fill"
    state = "Holes[C] — the levels fall, as the order decides"
    x: Op[Holes[Container]]
    model: Op[Predictor]
    _: KW_ONLY
    order: Schedule
    steps: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class LeftToRight(Order):
    """Fill the first hole: one element at a time, in order (the holes view of decoding; walk gives the tree view)."""
    title = "Autoregressive order"
    state = "Holes[C] — known up to i"

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    def __call__(self) -> Holes[Any]: ...


@dataclass(frozen=True)
class MostConfident(Order):
    """Fill the holes the model is surest of, more each step (a cosine schedule), until none is left."""
    title = "Unmasking (MaskGIT, masked diffusion)"
    state = "Holes[C] — some holes at 1, the rest known"

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    def __call__(self) -> Holes[Any]: ...


@dataclass(frozen=True)
class AllAtOnce(Order):
    """Lower every level by one step along the predicted velocity (Euler): noise, undone."""
    title = "Sampling a flow (diffusion)"
    state = "Holes[C] — every element at level t"

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    def __call__(self) -> Holes[Any]: ...


@dataclass(frozen=True)
class PerElement(Order):
    """Each element follows its own schedule (the near future clean, the far future noisy): between LeftToRight and together."""
    title = "Diffusion forcing sampling"
    state = "Holes[C] — a level for each element"

    holes: Op[Holes[Any]]
    pred: Op[Prediction]

    def __call__(self) -> Holes[Any]: ...


# ═══ WalkOp[T, O]: Tree → Path ══════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Walk(WalkOp[PartialTree[Any, Any], Path]):
    """Grow the known part of a tree from its roots, steps times, a chooser deciding which edges to follow and
    which leaves to keep; then the path to a kept leaf. Sampling, greedy decoding, beam search, best-of-N and RL
    rollouts are walks with different choosers."""
    title = "Walk"
    state = "PartialTree — its known part, grown by the chooser"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    choose: Chooser
    steps: int

    def __call__(self) -> Path: ...


@dataclass(frozen=True)
class ChainOfThought(Walk):
    """A longer walk before the answer; the gains come from training the walk (R1)."""
    title = "Chain-of-thought / longer reasoning"
    function = "Walk"


# ═══ ChooseOp: Tree → next ════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Sample(ChooseOp):
    """Expand each kept leaf by one edge drawn from its options."""
    title = "Sampling"
    state = "PartialTree — one leaf per root"

    tree: Op[PartialTree[Any, Any]]

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Greedy(ChooseOp):
    """Expand each kept leaf by its likeliest edge."""
    title = "Greedy decoding"
    state = "PartialTree — one leaf per root"

    tree: Op[PartialTree[Any, Any]]

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Beam(ChooseOp):
    """Expand every kept leaf; keep the k likeliest children of each root."""
    title = "Beam search"
    state = "k leaves per root and their log-probabilities"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    k: int

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class NPaths(ChooseOp):
    """n paths from each root side by side, each grown by its own chooser: n samples per prompt (best-of-N, GRPO)."""
    title = "Several paths per root (best-of-N, groups)"
    state = "n independent leaves per root"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    n: int
    choose: Chooser

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TeacherForcing(ChooseOp):
    """Expand each leaf by the next given edge: scoring the path walked is teacher forcing."""
    title = "Teacher forcing (walking the data's path)"
    state = "one leaf per root, on the data's path"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    edges: Seq

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Speculative(ChooseOp):
    """The draft walks k edges ahead greedily, the tree's model checks them in one pass, the agreeing prefix is kept:
    greedy decoding, in fewer of the big model's passes."""
    title = "Speculative decoding"
    state = "the accepted leaf, and a draft model's guesses past it"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    draft: PartialTree[Any, Any]
    k: int = 4

    def __call__(self) -> PartialTree[Any, Any]: ...


# ═══ ExtendOp: the list a PartialSeq stands for ═══════════════════════════════════════════════════


@dataclass(frozen=True)
class Unroll(ExtendOp[PartialSeq[Any], list[Any]]):
    """The list a PartialSeq stands for: start, step(start), step(step(start)), … steps of them."""
    title = "Unroll"
    state = "S — any state"
    tree: Op[PartialSeq[Any]]
    _: KW_ONLY
    steps: int

    def __call__(self) -> list[Any]: ...


@dataclass(frozen=True)
class Iteration(Unroll):
    """Rounds of collecting and learning (policy iteration, self-play, expert iteration): a script's repeat
    (program.py), since each round's fit is a statement."""
    title = "Iteration (rounds of a program)"
    function = "repeat"


# ═══ TrainSetting: updates without a gradient ═════════════════════════════════════════════════════


@dataclass(frozen=True)
class Langevin(TrainSetting[Container, Container]):
    """x ← x − η·∇E(x) + √(2η)·ε: samples of exp(−energy), with the gradient from autograd."""
    title = "Energy-based models (Langevin)"
    state = "a sample, moving"
    x: Op[Container]
    _: KW_ONLY
    energy: Predictor
    step_size: float = 0.01

    def __call__(self) -> Container: ...


@dataclass(frozen=True)
class EvolutionStrategy(TrainSetting[Dist, Dist]):
    """Draw a population (a Set of parameters) from the search distribution, score them, move it toward the better
    ones: it works when nothing is differentiable (CMA-ES keeps a covariance too)."""
    title = "Evolution strategies (no gradient)"
    state = "a search distribution over the parameters"
    x: Op[Dist]
    _: KW_ONLY
    fitness: Callable[[Tensor], Tensor]
    population: int = 32

    def __call__(self) -> Dist: ...


# ═══ ExtendOp[P, O]: Tree → Tree; RewriteOp: conditions and guidance ════════════════════


@dataclass(frozen=True)
class Temperature(ExtendOp[PartialTree[Any, Any]]):
    """The options' logits divided by t: below 1 sharper (toward greedy), above 1 flatter."""
    title = "Sampling temperature"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    t: float

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TopK(ExtendOp[PartialTree[Any, Any]]):
    """Only the k likeliest edges stay possible."""
    title = "Top-k sampling"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    k: int

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TopP(ExtendOp[PartialTree[Any, Any]]):
    """Only the likeliest edges whose probabilities add up to p stay possible."""
    title = "Top-p (nucleus) sampling"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    p: float

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Given(RewriteOp[Predictor, Predictor]):
    """A conditional model with its condition fixed (None: no condition): the two models guidance mixes."""
    title = "A condition, fixed"

    model: Op[Predictor]
    condition: Op[Value] | None

    def __call__(self) -> Predictor: ...


@dataclass(frozen=True)
class CFG(RewriteOp[Predictor, Predictor]):
    """u + w·(c − u): extrapolate from the unconditional prediction toward the conditional one, for a tree's options or
    a fill's model."""
    title = "Classifier-free guidance"
    model: Op[Predictor]
    uncond: Op[Predictor]
    _: KW_ONLY
    w: float

    def __call__(self) -> Predictor: ...


@dataclass(frozen=True)
class EpsilonGreedy(ExtendOp[PartialTree[Any, Any]]):
    """With probability ε a uniform edge, else the likeliest."""
    title = "Exploration vs exploitation (ε-greedy)"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    eps: float

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class ToolUse(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any]]):
    """When a walk emits the call token, follow writes the tool's answer (a calculator, a search, an interpreter)."""
    title = "Tool use"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    tool: Callable[[Any], Tensor]
    call: int

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class KVCache(ExtendOp[PartialTree[Any, Any]]):
    """The tree's known nodes keep what the model computed for them, so expanding a node costs one position."""
    title = "KV caching"
    state = "each known node keeps its keys and values"

    tree: Op[PartialTree[Any, Any]]

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class WorldModel(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any]]):
    """The environment's follow (and reward, done) replaced by a learned model of them: walks, searches and plans in
    imagination (Dreamer, MuZero)."""
    title = "World models (a learned follow)"

    tree: Op[PartialTree[Any, Any]]
    world: Op[Model[Container, Container]]

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class MPC(ExtendOp[PartialTree[Any, Any]]):
    """Options that look ahead: random action sequences simulated in a world, all the probability on the first action
    of the best."""
    title = "Planning (random shooting / MPC)"
    state = "the random plans tried from each node"
    tree: Op[PartialTree[Any, Any]]
    world: Op[PartialTree[Any, Any]] | None = None
    _: KW_ONLY
    horizon: int = 5
    samples: int = 64

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class MCTS(ExtendOp[PartialTree[Any, Any]]):
    """Options improved by search: grow a tree by PUCT (the options as priors), back up rewards and values, return the
    visit counts. Walk it to search; train toward it to amortize the search (AlphaZero)."""
    title = "MCTS (tree search)"
    state = "a search tree per node: priors, visit counts, values"
    tree: Op[PartialTree[Any, Any]]
    _: KW_ONLY
    simulations: int = 64
    two_player: bool = False

    def __call__(self) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class CFGDropout(RewriteOp[Predictor]):
    """The condition dropped with probability p while training, so one model is both conditional and unconditional."""
    title = "Classifier-free guidance training"
    model: Op[Predictor]
    _: KW_ONLY
    p: float = 0.1

    def __call__(self) -> Predictor: ...


@dataclass(frozen=True)
class KNNLM(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any]]):
    """Options mixed with the next tokens of the k nearest stored contexts: an LM that can look things up."""
    title = "kNN-LM (a memory of contexts)"
    tree: Op[PartialTree[Any, Any]]
    memory: Op[Index]
    embed: Op[Predictor]
    _: KW_ONLY
    weight: float = 0.25

    def __call__(self) -> PartialTree[Any, Any]: ...


# ═══ SearchOp[O]: Index × element → Set ═════════════════════════════════════════════════


@dataclass(frozen=True)
class Retrieve(SearchOp[Temporal]):
    """The k documents nearest the query's embedding, put in front of it as one prompt (then walk the LM's tree)."""
    title = "Retrieval-augmented generation (retrieve)"
    index: Op[Index]
    documents: Op[Set]
    query: Op[Temporal]
    embed: Op[Predictor]
    _: KW_ONLY
    k: int = 4

    def __call__(self) -> Temporal: ...


@dataclass(frozen=True)
class HardNegatives(SearchOp[Set]):
    """The nearest elements that are not the match: harder negatives for a contrastive loss."""
    title = "Hard-negative mining"
    index: Op[Index]
    queries: Op[Value]
    positives: Op[Value]
    _: KW_ONLY
    k: int = 8

    def __call__(self) -> Set: ...


@dataclass(frozen=True)
class KNN(SearchOp[Prediction]):
    """k-nearest-neighbour prediction: each query's k nearest stored examples (index.search), their labels voted
    (classes) or averaged (real values), weighted by distance. Nothing to fit: insert the examples, then ask."""
    title = "k-nearest neighbours (classification, regression)"
    index: Op[Index]
    queries: Op[Value]
    labels: Op[Value]
    _: KW_ONLY
    k: int = 5

    def __call__(self) -> Prediction: ...


# ═══ RewriteOp[M, O]: Model → Model′ ════════════════════════════════════════════════════


@dataclass(frozen=True)
class Observe(RewriteOp[nn.Module, nn.Module]):
    """A model that returns what one of its modules computed: the activations probes, SAEs and circuits study."""
    title = "Reading activations"

    model: Op[nn.Module]
    at: Op[nn.Module]

    def __call__(self) -> nn.Module: ...


@dataclass(frozen=True)
class Patch(RewriteOp[nn.Module, nn.Module]):
    """A model with one module's output replaced (by another input's activations): which components carry a behaviour?"""
    title = "Activation patching (circuits)"

    model: Op[nn.Module]
    at: Op[nn.Module]
    _: KW_ONLY
    replace: Callable[[Tensor], Tensor]

    def __call__(self) -> nn.Module: ...


@dataclass(frozen=True)
class Steer(RewriteOp[nn.Module, nn.Module]):
    """α·direction added to one module's output: features are directions, and moving along one changes the behaviour."""
    title = "Steering along a direction"
    model: Op[nn.Module]
    at: Op[nn.Module]
    direction: Op[Tensor]
    _: KW_ONLY
    alpha: float = 1.0

    def __call__(self) -> nn.Module: ...


@dataclass(frozen=True)
class Autocast(RewriteOp[nn.Module, nn.Module]):
    """bf16 (or fp8) compute, float32 master weights."""
    title = "Low precision: training"
    function = "torch.autocast"


@dataclass(frozen=True)
class Compile(RewriteOp[nn.Module, nn.Module]):
    """torch.compile(module) fuses its ops; attention picks flash kernels by itself."""
    title = "Hardware-aware kernels"
    side = "model"
    function = "torch.compile"


# ═══ LayerOp[A, B]: A → B, a stateful nn.Module ═══════════════════════════════════════════════════
# Layers torch already has (nn.Linear, nn.Conv2d, nn.MultiheadAttention, nn.GRU, nn.LayerNorm, nn.Dropout, an MLP of
# them, …) are not methods here: Layer wraps any of them. What follows are the layers torch does not have.


@dataclass(frozen=True, eq=False)
class Layer(LayerOp[Any, Any]):
    """Any torch module as a layer over its input: Layer(x, module=nn.Linear(64, 10)), Layer(x, module=nn.GRU(64, 64)).
    A linear model is Layer(x, module=nn.LazyLinear(n)): linear or logistic regression by the loss its target picks, an
    SVM with Hinge, closed form with least_squares."""
    title = "A torch layer (any nn.Module)"
    x: Op[Any]
    _: KW_ONLY
    module: nn.Module

    def __call__(self) -> Any: ...


@dataclass(frozen=True, eq=False)
class Network(LayerOp[Container, Prediction]):
    """embed → position → [aggregate, MLP] × depth → pool → readout, each slot chosen from the input type (at the first
    call) and the target's (Embed, AutoAggregate, Pool, Readout); mixer and mlp replace a slot's choice with a layer
    (a scan, experts)."""
    title = "Network (each layer chosen by the types)"
    x: Op[Container]
    _: KW_ONLY
    target: Any
    d: int = 64
    depth: int = 2
    mixer: LayerOp[Any, Any] | None = None
    mlp: LayerOp[Any, Any] | None = None

    def __call__(self) -> Prediction: ...


@dataclass(frozen=True, eq=False)
class Encoder(LayerOp[Container, Value]):
    """A network from any container to one vector per example: the towers of CLIP, a reward model, a critic."""
    title = "Embedding models (a container to one vector)"
    x: Op[Container]
    _: KW_ONLY
    dim: int

    def __call__(self) -> Value: ...


@dataclass(frozen=True, eq=False)
class Embed(LayerOp[Container, Container]):
    """By what the elements hold: classes → a row of a lookup table (one more for [MASK]); real values → a linear map."""
    title = "Embeddings"
    x: Op[Container]
    _: KW_ONLY
    d: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class Readout(LayerOp[Container, Prediction]):
    """By what the target holds: a logit per class, a value per real number, one readout per field of a record."""
    title = "Readout"
    x: Op[Container]
    _: KW_ONLY
    target: Any
    d: int

    def __call__(self) -> Prediction: ...


@dataclass(frozen=True, eq=False)
class LearnedPositions(LayerOp[Container, Container]):
    """A learned vector added at each position of every Seq level (Temporal, Spatial: a Grid has two); a Set, a Graph
    or a Tree gets none."""
    title = "Positional encoding: learned"
    x: Op[Container]
    _: KW_ONLY
    d: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class SinusoidalPositions(LayerOp[Container, Container]):
    """Fixed sin/cos features of each position at geometrically spaced frequencies, added."""
    title = "Positional encoding: sinusoidal"
    x: Op[Container]
    _: KW_ONLY
    d: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class MoE(LayerOp[Container, Container]):
    """A router sends each element to its top-k experts (MLPs) and sums their gate-weighted outputs."""
    title = "Mixture of experts"
    x: Op[Container]
    _: KW_ONLY
    d: int
    experts: int = 8
    k: int = 2

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class Autoencoder(LayerOp[Container, Container]):
    """encode to a smaller container (fewer positions, few channels), decode back: the latent must keep what matters,
    and generation can happen there (latent diffusion). Its .encode and .decode are the two halves."""
    title = "Latent space / bottleneck"
    x: Op[Container]
    _: KW_ONLY
    latent: int

    def __call__(self) -> Container: ...

    def encode(self, x: Container, /) -> Container: ...

    def decode(self, z: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class SAE(LayerOp[Container, Container]):
    """Activations → a wide, sparse code → activations, trained by reconstruction plus an L1 penalty: each code unit
    tends to be one feature."""
    title = "Sparse autoencoders (superposition)"
    x: Op[Container]
    _: KW_ONLY
    d: int
    features: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class RandomFourierFeatures(LayerOp[Value, Value]):
    """Random Fourier features of a shift-invariant kernel (RBF by default): a linear layer on them is a kernel machine,
    so kernel ridge regression is least_squares on it and a kernel SVM is Hinge on it."""
    title = "Kernel methods (random features)"
    x: Op[Value]
    _: KW_ONLY
    features: int = 1024
    bandwidth: float = 1.0

    def __call__(self) -> Value: ...


@dataclass(frozen=True, eq=False)
class Residual(LayerOp[Container, Container]):
    """h + f(norm h): the layer edits the stream instead of replacing it."""
    title = "Residual connections"
    x: Op[Container]
    _: KW_ONLY
    f: nn.Module

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class AutoAggregate(LayerOp[Container, Container]):
    """What each element reads, level by level of the container: Graph, Tree → message passing · causal Temporal →
    causal attention (a selective scan when long) · Spatial (a large Grid) → convolution · several levels → axial ·
    else attention over all."""
    title = "Choosing the aggregation from the container"
    x: Op[Container]
    _: KW_ONLY
    d: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class SSM(LayerOp[Seq, Seq]):
    """A linear recurrence whose coefficients come from the input (S4, Mamba, linear attention): every earlier element
    read, in linear time."""
    title = "State-space models / linear recurrences"
    state = "s_t = a_t·s_{t−1} + b_t, run as a parallel scan"
    x: Op[Seq]
    _: KW_ONLY
    d: int

    def __call__(self) -> Seq: ...


@dataclass(frozen=True, eq=False)
class GNN(LayerOp[Graph, Graph]):
    """Each node reads its own features and the mean along its incoming edges; in a tree, children pass up to parents."""
    title = "Message passing (GNN)"
    x: Op[Graph]
    _: KW_ONLY
    d: int

    def __call__(self) -> Graph: ...


@dataclass(frozen=True, eq=False)
class Axial(LayerOp[Container, Container]):
    """One aggregation per level of a nested container (a video's frames, then its rows, then its columns), the other
    levels as batch; summed."""
    title = "Axial (nested structures)"
    x: Op[Container]
    _: KW_ONLY
    d: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class UNet(LayerOp[Grid, Grid]):
    """Down to a coarse grid and back up, with skip connections: each element reads a wide neighbourhood."""
    title = "Encoder–decoder hierarchy (U-Net)"
    x: Op[Grid]
    _: KW_ONLY
    d: int
    levels: int = 2

    def __call__(self) -> Grid: ...


@dataclass(frozen=True, eq=False)
class RetrievalAttention(LayerOp[tuple[Container, Index], Container]):
    """Each element reads the k nearest entries of an external memory (an Index), softmax-weighted."""
    title = "Retrieval (attention over a memory)"
    x: Op[tuple[Container, Index]]
    _: KW_ONLY
    k: int

    def __call__(self) -> Container: ...


@dataclass(frozen=True, eq=False)
class Pool(LayerOp[Container, Value]):
    """A container's features → one vector per example: a causal Temporal keeps its last position, the one that read
    everything; anything else, the mean."""
    title = "Pooling (mean / last position)"

    x: Op[Container]

    def __call__(self) -> Value: ...



# ═══ A live policy's walks: WalkOp ═══════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Collector(WalkOp[Environment, Dataset[Path]]):
    """Walks of the environment with the policy as it is when each batch is drawn: on-policy data, read inside the
    fit that changes the policy (torchrl's collectors)."""
    title = "Collector (walks of a live policy)"
    tree: Op[Environment]
    policy: Op[Predictor]
    _: KW_ONLY
    steps: int
    batch: int

    def __call__(self) -> Dataset[Path]: ...


# ═══ Examples: use cases that only read (expressions; not listed) ═══════════════════════════════
# An expression use case is a function that builds a tree of ops, nothing run: calling the tree evaluates it.


def inpaint(model: Op[Predictor], image: Op[Grid], missing: Op[Tensor], *, steps: int = 16) -> Op[Container]:
    """Fill only some holes: the known pixels stay at level 0."""
    return Fill(Holes(image, missing), model, order=AllAtOnce(), steps=steps)


def decode_with_search(lm: Op[Predictor], prompt: Op[Temporal], *, steps: int = 32) -> dict[str, Op[Path]]:
    """The same tree, walked four ways: one state type (PartialTree), different choosers and reshapes."""
    tree = LMTree(lm, prompt)
    return {"sampled": Walk(TopP(Temperature(tree, t=0.8), p=0.9), choose=Sample(), steps=steps),
            "beam": Walk(tree, choose=Beam(k=4), steps=steps),
            "n samples": Walk(tree, choose=NPaths(n=8, choose=Sample()), steps=steps),
            "searched": Walk(MCTS(tree, simulations=64), choose=Greedy(), steps=steps)}


def interpret(model: Op[Predictor], layer: Op[nn.Module], x: Op[Container], direction: Op[Tensor], *,
              alpha: float = 1.0) -> dict[str, Op[Any]]:
    """Read a layer's activations, steer along a direction, and attribute the output to the input: all reads."""
    return {"activations": Observe(model, layer), "steered": Steer(model, layer, direction, alpha=alpha),
            "attribution": Attribution(x, model)}


def speculative_decoding(big: Op[Predictor], small: Op[Predictor], prompt: Op[Temporal], *, k: int = 4,
                         length: int = 64) -> Op[Path]:
    """Speculative decoding: a small model drafts k tokens, the big one checks them in one pass. The same output as
    the big model's greedy decoding, in fewer of its passes."""
    return Walk(LMTree(big, prompt), choose=Speculative(draft=LMTree(small, prompt), k=k), steps=length)


def self_consistency(answers: Op[Value], *, n: int = 8) -> Op[Value]:
    """Self-consistency: n chains of thought per prompt (answers: the final answer of each), and the most frequent."""
    return MajorityVote(answers, n=n)


# ═══ Printing ═════════════════════════════════════════════════════════════════════════════════════

NEW = {"Tokenization (BPE, SentencePiece, bytes)", "Image tokenizer (VQ-VAE, VQGAN)", "Audio codec (EnCodec, residual quantization)",
       "Index (an empty one)", "Index training (IVF centroids, PQ codebooks)", "Index insertion", "Index deletion", "Codec fitting (BPE merges, a vocabulary)",
       "Collector (walks of a live policy)", "Replay buffer (empty)", "An expression on each batch", "Data filtering by fraction",
       "Evaluation (a metric over a dataset)", "Accumulate (a scan across batches)", "First batch", "Retrieval-augmented generation (retrieve)",
       "kNN-LM (a memory of contexts)", "Near-duplicate removal (MinHash / LSH)", "Hard-negative mining", "Fill", "Autoregressive order",
       "Unmasking (MaskGIT, masked diffusion)", "Sampling a flow (diffusion)", "Diffusion forcing", "Diffusion forcing sampling", "Training",
       "Optimizers (SGD, momentum, Adam, Muon)", "KV caching", "A path from a tree", "Sampling", "Several paths per root (best-of-N, groups)",
       "Teacher forcing (walking the data's path)", "Training (reinforcement learning)", "Log-probability", "Retrieval accuracy", "Blank (where generation starts)",
       "A condition, fixed", "Objective (a split, then its loss)", "Minibatches", "Classifier-free guidance training", "Recurrence (RNN / LSTM / GRU)",
       "State-space models / linear recurrences", "Walk", "Classification", "Regression", "Linear models (linear and logistic regression)",
       "Kernel methods (random features)", "k-nearest neighbours (classification, regression)", "Hinge loss (SVM)",
       "Least squares (closed form, ridge)",
       # scikit-learn's API: estimators, their fitting, transductive methods, metrics
       "scikit-learn estimator", "Decision trees, random forests, gradient boosting", "Support vector machines (kernel SVM)",
       "Naive Bayes", "Gaussian processes", "k-means", "Mixture models (GMM, EM)", "PCA (dimensionality reduction)",
       "Standardization (feature scaling)", "Fitting an estimator (fit, partial_fit)", "Fit and predict (transductive)",
       "Density clustering (DBSCAN, HDBSCAN)", "Hierarchical and spectral clustering", "Fit and transform (transductive)",
       "Neighbour embeddings (t-SNE, UMAP)", "Whole-dataset metric", "Classification metrics (AUC, F1, precision / recall, confusion matrix)",
       "Streaming metric", "Calibration error, FID (streaming)",
       # sub-datasets: sampling and splitting
       "Random subsampling", "Resampling (importance sampling, bootstrap)", "Class rebalancing (over- and undersampling)",
       "Train / validation / test split", "Splits from a splitter", "k-fold cross-validation",
       "Save (a checkpoint)", "Load (a checkpoint)"}


def _paint(code: str) -> Callable[[str], str]:
    """An ANSI colour, or nothing when the output isn't a terminal (or NO_COLOR is set)."""
    import os
    import sys

    on = (sys.stdout.isatty() or os.environ.get("FORCE_COLOR")) and not os.environ.get("NO_COLOR")
    return (lambda t: f"\033[{code}m{t}\033[0m") if on else (lambda t: t)


def _about(g: type[Method]) -> str:
    return g.__dict__.get("about") or " ".join((inspect.getdoc(g) or "").split("\n\n")[0].split())


def _value(v: Any) -> str:
    """A default as written: "bpe", 0.1, Optimizer()."""
    return f'"{v}"' if isinstance(v, str) else repr(v)


def _parameters_text(fn: Callable[..., Any], skip: int = 1) -> str:
    """A method's parameters as written, without self (skip=0 for a command's function): (paths: Path, scores: Value,
    /)."""
    out, slash, starred = [], False, False
    params = list(inspect.signature(fn).parameters.values())[skip:]
    for p in params:
        starred = starred or p.kind == p.VAR_POSITIONAL
        if p.kind == p.KEYWORD_ONLY and not starred:   # a bare * before the first keyword-only parameter
            if slash:
                out.append("/")
                slash = False
            out.append("*")
            starred = True
        if p.kind == p.VAR_KEYWORD and str(p.annotation).endswith(".kwargs"):
            continue
        if slash and p.kind != p.POSITIONAL_ONLY:
            out.append("/")
            slash = False
        slash = slash or p.kind == p.POSITIONAL_ONLY
        if p.kind == p.VAR_POSITIONAL and str(p.annotation).endswith(".args"):
            out.append("*" + str(p.annotation).removesuffix(".args"))
            continue
        star = "*" if p.kind == p.VAR_POSITIONAL else "**" if p.kind == p.VAR_KEYWORD else ""
        text = f"{star}{p.name}" + (f": {p.annotation}" if p.annotation is not inspect.Parameter.empty else "")
        out.append(text + (f" = {_value(p.default)}" if p.default is not inspect.Parameter.empty else ""))
    if slash:
        out.append("/")
    return f"({', '.join(out)})"


def _methods(cls: type) -> list[tuple[str, Callable[..., Any]]]:
    """The methods a class defines itself, its __call__ first: what it does to data, and a scan's init and step."""
    own = [(n, f) for n, f in cls.__dict__.items() if inspect.isfunction(f) and (n == "__call__" or not n.startswith("_"))]
    return sorted(own, key=lambda nf: nf[0] != "__call__")


def _signature_text(name: str, fn: Callable[..., Any], skip: int = 1, cls: type | None = None) -> str:
    """name(params) -> returns, for __call__ just (params) -> returns, its type parameters shown when it has some. An
    op's __call__ takes nothing, so its inputs (its positional fields) are shown: (paths: Op[Path], …) -> Path."""
    tparams = getattr(fn, "__type_params__", ())
    generic = f"[{', '.join(_type_parameter(t) for t in tparams)}]" if tparams else ""
    ret = inspect.signature(fn).return_annotation
    if name == "__call__" and isinstance(cls, type) and issubclass(cls, Op):   # an op: its fields; a group's, annotated
        text = _fields_text(cls, kw_only=False) if is_dataclass(cls) else ", ".join(f"{k}: {v}" for k, v in inspect.get_annotations(cls).items())
        return f"{generic}({text}) -> {ret}"
    return f"{'' if name == '__call__' else name}{generic}{_parameters_text(fn, skip)} -> {ret}"


def _type_parameter(t: Any) -> str:
    """C, **R = [], In = C, C: Container: a type parameter as written in a class header."""
    star = "**" if isinstance(t, ParamSpec) else "*" if isinstance(t, TypeVarTuple) else ""
    bound = getattr(t, "__bound__", None)
    text = f"{star}{t.__name__}" + (f": {getattr(bound, '__name__', bound)}" if bound is not None else "")
    default = getattr(t, "__default__", NoDefault)
    if default is not NoDefault:
        shown = "[" + ", ".join(map(_type_text, default)) + "]" if isinstance(default, (list, tuple)) else _type_text(default)
        text += f" = {shown}"
    return text


def _header(cls: type) -> str:
    """A class header as written in this file: BestOfN(ReduceOp[Path, Path]), ReduceOp[C, A]."""
    if "group" in cls.__dict__:
        params = getattr(cls, "__type_params__", ())
        return cls.__name__ + (f"[{', '.join(map(_type_parameter, params))}]" if params else "")
    source = inspect.getsource(cls)
    return source[source.index("class ") + 6 : source.index(":\n")]


def _fields_text(cls: type, kw_only: bool) -> str:
    out = []
    for f in fields(cls) if is_dataclass(cls) else ():
        if f.kw_only != kw_only:
            continue
        default = (_value(f.default) if f.default is not MISSING else
                   _value(f.default_factory()) if f.default_factory is not MISSING else None)
        out.append(f"{f.name}: {f.type}" + (f" = {default}" if default is not None else ""))
    return ", ".join(out)


def _settings_text(cls: type) -> str:
    """Its settings, the keyword-only fields, as written: n: int, kind: str = "bpe"."""
    return _fields_text(cls, kw_only=True)


def _members(base: type[Method]) -> list[Entry]:
    """The methods whose group is base: its subclasses that declare a title, or its commands."""
    return [e for e in ENTRIES if e.base is base or (e.cls is not None and group_class(e.cls) is base)]


def print_catalog(explain: bool = False, short: bool = False) -> None:
    """By framework, family and group. Each group's base classes, with the type parameters and the __call__ every
    method of theirs agrees with (pyright checks it); under each, its methods: the class as declared, its title, its
    own __call__ (a scan's init and step too) and its settings. explain adds what each does; short is one line each."""
    bold, cyan, yellow, magenta, dim, green = _paint("1"), _paint("1;36"), _paint("33"), _paint("35"), _paint("2"), _paint("32")
    for heading, families in FRAMEWORKS.values():
        print(bold(f"\n━━━━ {heading} ━━━━"))
        for family in families:
            print(bold(f"\n══ {FAMILIES[family]} ══"))
            for bases in (b for b in GROUPS.values() if b[0].family == family):
                for base in bases:
                    print(f"\n{cyan(_header(base))}  {dim(base.form)}")
                    if "__call__" in base.__dict__ and "title" not in base.__dict__:
                        for name, fn in _methods(base):
                            print(f"  {yellow(_signature_text(name, fn, cls=base))}")
                    print(dim(textwrap.fill(_about(base), 110, initial_indent="  ", subsequent_indent="  ")))
                    for e in _members(base):
                        mark = green("★ ") if e.name in NEW else ""
                        if short:
                            state = f"  {dim('·')} {magenta('state: ' + e.state)}" if e.state else ""
                            print(f"  - {mark}{bold(e.name)}: {yellow(e.signature)}{state}")
                            continue
                        if e.fn is not None:   # a command: its function, settings keyword-only
                            print(f"\n  @cmd  {mark}{dim(e.name)}")
                            if e.function != e.fn.__name__:
                                print(f"    {dim('→ ' + e.function)}")
                            print(f"    {yellow(_signature_text(e.fn.__name__, e.fn, skip=0))}")
                            if explain:
                                print(dim(textwrap.fill(e.explanation, 110, initial_indent="    ", subsequent_indent="    ")))
                            continue
                        cls = e.cls
                        assert cls is not None
                        name = cls.__name__ if cls is base else _header(cls).replace(cls.__name__, bold(cls.__name__), 1)
                        print(f"\n  {name}  {mark}{dim(e.name)}")
                        if cls.function:
                            print(f"    {dim('→ ' + cls.function)}")
                        for mname, fn in _methods(cls):
                            print(f"    {yellow(_signature_text(mname, fn, cls=cls))}")
                        if _settings_text(cls):
                            print(magenta(textwrap.fill(_settings_text(cls), 110, initial_indent="    ", subsequent_indent="      ")))
                        if cls.state:
                            print(f"    {dim('state: ' + cls.state)}")
                        if explain:
                            print(dim(textwrap.fill(e.explanation, 110, initial_indent="    ", subsequent_indent="    ")))
    print(bold("\n══ META-PRIMITIVES · properties of the groups ══\n"))
    for e in (e for e in ENTRIES if e.group == "meta"):
        print(f"  - {bold(e.name)}: {cyan(e.signature)}" + (dim(f"\n      {e.explanation}") if explain else ""))
    print(bold("\n══ PHENOMENA · observed, not computed ══\n"))
    for e in (e for e in ENTRIES if e.group == "phenomenon"):
        print(f"  - {bold(e.name)}" + (dim(f"\n      {e.explanation}") if explain else ""))
    rows = [e for e in ENTRIES if e.group in GROUPS]
    stmts = [e for e in rows if e.fn is not None]
    bases = [b for bs in GROUPS.values() for b in bs]
    print(dim(f"\n{len(rows)} methods in {len(GROUPS)} groups ({len(bases)} base classes), {sum(bool(e.state) for e in rows)} carrying a state · "
              f"{len(stmts)} statements ({sum(e.changes is not None for e in stmts)} changing their argument) · "
              f"{sum(e.side == 'agnostic' for e in rows)} model-agnostic, {sum(e.side == 'model' for e in rows)} model-dependent"))


if __name__ == "__main__":
    import sys

    print_catalog(explain="--explain" in sys.argv, short="--short" in sys.argv)
