"""
catalog.py: every method in the original list. An op (an expression) is a class: a frozen dataclass whose fields
are its settings, whose __call__ takes the data, whose docstring says what it does, and whose group (the class it
subclasses) says what kind of thing it is, with the group's type parameters filled in. A command (a statement) is a
function, marked @cmd with its group: an imperative function, its data positional, its settings keyword-only:

    @dataclass(frozen=True)
    class BestOfN(ReduceOp[Path, Path, [Value]]):  # an expression: best-of-N is a fold, a Path in (and Values), a Path out
        n: int                              # a setting
        def __call__(self, paths: Path, scores: Value, /) -> Path: ...

    @cmd(TrainCmd, "Training")                          # a statement: it changes a module (!)
    def train(model: nn.Module, objective: Callable[..., Tensor], data: Dataset[Any], /, *, steps: int) -> None: ...

    BestOfN(n=16)(paths, scores)            # configure, then call: a value, an op to inspect and rewrite
    train(net, loss, corpus, steps=200)     # a line of its own, run now: net changes in place, nothing is returned

Ops are lazy pipelines (a program is a tree of them, rewritten before it runs); commands are not: a command that
stands for several does its dispatching in its own body. @cmd returns the function as it is: for now an identity,
later where commands are served as MCP tools (name, docstring and type hints are all a tool needs).

Expressions take batches (a Container, in memory), build values and change nothing: queries. Statements take
datasets, or change something in place: writes, and the blocking work that needs every batch. The interface only:
bodies are left to the implementation (torch, torchrl, your own).

Each group is a base class, and its __call__ says what its methods do, in its type parameters. R is what else a
method takes (nothing by default); pyright checks every op's own __call__ against its group's. A command group's
__call__ is the form its functions take.

OPS · expressions: values in, values out (a batch, a tree, a model as a value), nothing changes
  ConvertOp[A, B, **R]          (x: A, *R) -> B                  anything in, anything out (mixing a batch)
    ElementwiseOp[A, B, **R]    (x: A, *R) -> B                  …one example at a time (augmenting, shifting, filling)
    LayerOp[A, B]               (x: A) -> B                      …a stateful nn.Module: a layer
  ReduceOp[C, A, **R]           (x: C, *R) -> A                  a set or a sequence to one element, in order
  ScoreOp[P, O, **R]            (pred: P, *R) -> O               an element to a scalar: how bad a prediction is
    LossOp[P, T]                (pred: P, target: T) -> ℝ        …to minimize, differentiable
    MetricOp[P, T]              (pred: P, target: T) -> ℝ        …to report, never differentiated
  ExtendOp[P, O, **R]           (p: P, *R) -> O                  a tree to a tree: how it goes on
  ChooseOp                      (tree) -> tree                   a tree to its next step: a walk's chooser
  SearchOp[O, **R]              (index: Index, *R) -> O          what is built on index.search
  WalkOp[T, O, **R]             (x: T, *R) -> O                  a tree to the paths walked in it
  RewriteOp[M, O, **R]          (model: M, *R) -> O              a model seen another way: no weights of its own
  TrainSetting[A, B, **R]       (x: A, *R) -> B                  a part of training, given to TrainCmd

COMMANDS · statements, functions (@cmd): making new state, changing it in place (!), or reading a whole dataset
  TrainCmd[X, **R]              (x: X!, *R) -> None              fit to data: a loss, a closed form, an average
  OpCmd[C, A, **R]              (data: Dataset[C], *R) -> A      an op over a whole dataset
  CodecCmd[O, **R]              (*R) -> O                        data in and out: codecs, batches
  SaveLoadCmd[O, **R]           (*R) -> O                        a model's state to a file, and back
  CurateCmd[C, **R]             (data: Indexed[C], *R) -> Subset[C]   partition: keep, drop, reorder, resample examples
  PartitionCmd[C, **R]          (data: Indexed[C], *R) -> splits      partition: train / test, k folds
  NetworkCmd[O, **R]            (*R) -> O                        make a model, or set its weights directly
  DeployCmd[X, **R]             (x: X!, *R) -> None              change a model's nodes in place
  IndexCmd[O, **R]              (*R) -> O                        make an index, keep it up to date

MISC · not placed in a group yet
  MiscOp, MiscCmd               (*args) -> Any                   where walks and fills start, a fill's order, …

A layer (LayerOp) is an expression that is a stateful nn.Module (a data.Model): calling it reads its parameters
and changes nothing; making one allocates them; statements change them in place (train, lora, …). Layer wraps any
torch module, so the catalog lists only the layers torch does not have. Given, CFG and the other rewrites return
models too, but make nothing new.

A statement is never a value inside an expression: in a script (program.py) it is a line of its own, as a SQL
write or CREATE INDEX sits at the top of a statement. Update statements change the argument marked ! and return
None; dataset statements change nothing but read every batch. Weights is the subtype of Module whose architecture an
op leaves alone.

So BestOfN is a ReduceOp[Path, Path, [Value]] (a Path in and a Path out, given the Values that score it), Network a
LayerOp[Container, Prediction] (a layer: the target's type picks its readout, the first input sizes the rest),
train a TrainCmd (it changes a module, reading an objective and a dataset).

Supervised learning is train on (input, target) batches with the Loss its target picks: classes make it classification, real values
regression, for any model that predicts the target (Network, a linear layer, KNN, a boosted-trees estimator). Classical
methods are scikit-learn's, whose API comes in a few kinds, each one of ours: an estimator is made (sklearn) and
fitted (fit_estimator), its predict and transform are expressions, fit_predict and fit_transform read a whole dataset
(fit_predict, fit_transform), a splitter partitions one (folds), a metric reduces one (metric).

Curating, splitting and sampling all choose examples, so they all return a Subset: a sub-dataset that batches like
any other and remembers what chose it, so a run can log which examples each step saw.

What a statement changes is never a config: a config is a setting, and calling a create command makes the new
thing (tokenizer(vocab=32_000)), which commands then change and expressions read.

Each method is model-agnostic (any model is an opaque function to it, or it uses none) or model-dependent (it is
a layer, or it opens a model up). Phenomena are observed rather than computed; the meta-primitives are
properties of the groups; the well-known works are programs of methods (program.py).

    python catalog.py             prints the catalog: each group's base class and __call__, each method's class,
                                  its __call__ and its settings
    python catalog.py --explain   with what each one does
    python catalog.py --short     one line per method
"""

from __future__ import annotations

import copy
import inspect
import re
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import MISSING, dataclass, fields, is_dataclass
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


class Method:
    """The root of the catalog. A class with a group is a group; a class with a title is a method, registered as it
    is defined: a @dataclass(frozen=True) whose fields are its settings and whose __call__ takes the data."""

    title: ClassVar[str] = ""             # how the catalog prints a method
    state: ClassVar[str] = ""             # what it keeps, when its type carries a state
    side: ClassVar[str] = ""              # "agnostic" or "model"; the group's when empty
    changes: ClassVar[int | None] = None  # an update: which argument of __call__ it changes in place
    function: ClassVar[str] = ""          # a method torch already has: its name there (nothing to call here)
    signature: ClassVar[str] = ""         # such a method's signature, when not its group's form
    hook: ClassVar[str] = ""              # a group whose __call__ is written once: the method its methods write instead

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


class Expr(Method, data.Expr):
    """An expression method: on batches in memory, it changes nothing and makes nothing new. A model is an
    expression too (data.Expr), once a statement has made it."""


class Stmt(Method):
    """A command group. Its commands are functions (@cmd), not classes: each makes new state (and returns it, a model
    being an expression bound to its name), changes its first argument (!) in place and returns None, or reads a whole
    dataset. A line of its own, never inside an expression."""


COMMANDS: dict[str, Callable[..., Any]] = {}   # every command, by module and name: what MCP will list as tools


def cmd[F: Callable[..., Any]](group: type[Stmt] | None = None, title: str = "", *, side: str = "", function: str = "") -> Callable[[F], F]:
    """Mark a function as a command: an imperative function, run when called, a line of its own. Its positional
    parameters take the data, its keyword-only ones are its settings: train(net, loss, data, steps=200). Dispatching
    is done in its body, so nothing rewrites it. It returns the function as it is (an identity), the place MCP will
    hook into later; with a group and a title it is also listed in the catalog."""

    def mark(fn: F) -> F:
        COMMANDS[f"{fn.__module__}.{fn.__qualname__}"] = fn
        if group is not None:
            _register_command(fn, group, title, side, function)
        return fn

    return mark


def _is_command(f: Any) -> bool:
    return callable(f) and COMMANDS.get(f"{getattr(f, '__module__', '')}.{getattr(f, '__qualname__', '')}") is f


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
            if issubclass(cls, Stmt) != isinstance(c, Stmt) or changes(cls) != changes(c):
                raise TypeError(f"{cls.__name__}: {type(c).__name__} is not the same kind of method (expression, statement, update)")

    def __call__(self, *args: Any, **named: Any) -> Any:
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
    """A class built on a group without being one of its methods (a use case, examples.py): it is not registered,
    but an update still returns None."""
    if cls.changes is not None and inspect.signature(cls.__call__).return_annotation not in (None, "None"):
        raise TypeError(f"{cls.__name__}: an update changes its argument in place and returns None")


def _register_method(cls: type[Method]) -> None:
    g = group_class(cls)
    stmt = issubclass(cls, Stmt)
    if not stmt and cls.changes is not None:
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


def _render(cls: type[Method]) -> tuple[list[str], str, str]:
    """(inputs, output, state type) of a method: __call__'s positional parameters without a default (the one it
    changes marked !) → what it returns, a bounded type parameter shown as its bound."""
    g = group_class(cls)
    hooked = bool(g.hook) and g.hook in {n for k in cls.__mro__[: cls.__mro__.index(g)] for n in k.__dict__}
    call = getattr(cls, g.hook) if hooked else cls.__call__        # Curate's methods write indices; the group, __call__
    bounds = {t.__name__: getattr(t.__bound__, "__name__", t.__name__) for t in getattr(call, "__type_params__", ()) if t.__bound__ is not None}
    owner = g if hooked else next(k for k in cls.__mro__ if "__call__" in k.__dict__)   # an inherited call reads the class's parameters
    bounds |= {t.__name__: _type_text(a) for t, a in zip(getattr(owner, "__type_params__", ()), _parameters(cls, owner))}

    def short(annotation: Any) -> str:
        return _short(re.sub(r"\b\w+\b", lambda m: bounds.get(m.group(), m.group()), str(annotation)))

    sig = inspect.signature(call)
    params = [p for p in list(sig.parameters.values())[1:]
              if p.kind == p.VAR_POSITIONAL or (p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty)]
    ins = [short(p.annotation) + ("…" if p.kind == p.VAR_POSITIONAL else "") + ("!" if i == cls.changes else "") for i, p in enumerate(params)]
    returns = inspect.signature(g.__call__).return_annotation if hooked else sig.return_annotation
    return ins, short(returns), ""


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
    if _is_command(f):
        return _BY_FN.get(f)
    return _BY_CLASS.get(f if isinstance(f, type) else type(f))


def changes(f: Any) -> int | None:
    """Which argument f changes in place, when f is an update (None otherwise): a command that returns None changes
    its first. Expressions change nothing."""
    if _is_command(f):
        return 0 if inspect.signature(f).return_annotation in (None, "None") else None
    return None


def is_statement(f: Any) -> bool:
    """Whether f is a statement (a command): it makes new state, changes something or reads a dataset; never inside an
    expression."""
    return _is_command(f)


def _register_command(fn: Callable[..., Any], group: type[Stmt], title: str, side: str, function: str) -> None:
    i = changes(fn)
    ins, out = _render_command(fn, i)
    signature = " × ".join(ins) or "()" if i is not None else f"{' × '.join(ins) or '()'} → {out}"
    doc = inspect.getdoc(fn)
    if not doc:
        raise TypeError(f"{fn.__name__}: write what it does in its docstring")
    entry = Entry(group.group, title, signature, "", side or group.side, function or fn.__name__,
                  " ".join(doc.split("\n\n")[0].split()), None, i, fn, group)
    ENTRIES.append(entry)
    _BY_FN[fn] = entry


def _render_command(fn: Callable[..., Any], changes: int | None) -> tuple[list[str], str]:
    """(inputs, output) of a command: its positional parameters without a default (the one it changes marked !) →
    what it returns; its keyword-only parameters are settings, not inputs."""
    bounds = {t.__name__: getattr(t.__bound__, "__name__", t.__name__) for t in getattr(fn, "__type_params__", ()) if t.__bound__ is not None}

    def short(annotation: Any) -> str:
        return _short(re.sub(r"\b\w+\b", lambda m: bounds.get(m.group(), m.group()), str(annotation)))

    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind == p.VAR_POSITIONAL or (p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty)]
    ins = [short(p.annotation) + ("…" if p.kind == p.VAR_POSITIONAL else "") + ("!" if i == changes else "") for i, p in enumerate(params)]
    return ins, short(sig.return_annotation)


def phenomenon(name: str, explanation: str) -> None:
    ENTRIES.append(Entry("phenomenon", name, "", "", "", "", explanation))


def meta(name: str, groups: tuple[type[Method], ...], explanation: str) -> None:
    ENTRIES.append(Entry("meta", name, ", ".join(g.group for g in groups), "", "", "", explanation))


# ═══ Op groups ════════════════════════════════════════════════════════════════════════════════════
# An op is an expression: values in, values out (a batch, a tree, a model as a value), nothing changed. Each group's
# __call__ is what its methods do, in its own type parameters: ReduceOp[C, A] takes a C and gives an A. R is what else
# a method takes (none by default), so BestOfN, a ReduceOp[Path, Path, [Value]], takes a Path and a Value. A method's
# own __call__ names its inputs; pyright checks it against its group's.


class ConvertOp[A, B, **R = []](Expr):
    """A → B, anything in, anything out: what no narrower op says, such as mixing the examples of a batch or changing
    the container. ElementwiseOp (one example at a time) and LayerOp (a stateful module) are narrower kinds."""
    group, family, form, side = "convert", "op", "A → B", "agnostic"

    def __call__(self, x: A, /, *rest: R.args, **named: R.kwargs) -> B: ...


class ElementwiseOp[A, B, **R = []](ConvertOp[A, B, R]):
    """A ConvertOp on one example at a time: output example i is made from input example i alone, reading no other
    example of the batch (an augmentation, a shift, a mask, filling holes, a scan along one trajectory)."""
    group, family, form, side = "elementwise", "op", "example → example", "agnostic"

    def __call__(self, x: A, /, *rest: R.args, **named: R.kwargs) -> B: ...


class LayerOp[A, B](ConvertOp[A, B], Model[A, B]):
    """A layer: an expression that is a stateful nn.Module, (input) → output, its parameters its state. Making one
    allocates them (sizes it is not given are read from its first input, as torch's lazy modules do); calling it
    reads them; commands change them (TrainCmd, DeployCmd). Layer wraps any torch module; the methods below are the
    layers torch does not have."""
    group, family, form, side = "layer", "op", "A → B (an nn.Module)", "model"

    def __post_init__(self) -> None:
        nn.Module.__init__(self)
        for name, value in vars(self).items():   # a module given as a setting is a submodule: its parameters train too
            if isinstance(value, nn.Module):
                self._modules[name] = value

    def __call__(self, x: A, /) -> B: ...


class ReduceOp[C, A, **R = []](Expr):
    """Reduce a set or a sequence C to one element A, in order (left to right, as functools.reduce)."""
    group, family, form, side = "reduce", "op", "Set / Seq → element", "agnostic"

    def __call__(self, x: C, /, *rest: R.args, **named: R.kwargs) -> A: ...


class ScoreOp[P, O = Tensor, **R = []](Expr):
    """How bad a prediction P is (against R: a target, a weight): every loss, every surrogate objective, every metric.
    O is a number to minimize (a Tensor), or one per example (a Value)."""
    group, family, form, side = "score", "op", "element → scalar", "agnostic"

    def __call__(self, pred: P, /, *rest: R.args, **named: R.kwargs) -> O: ...


class LossOp[P, T = Container](ScoreOp[P, Tensor, [T]]):
    """A loss: how far a prediction is from its target, (input, target) → a number to minimize, differentiable."""
    group, family, form, side = "loss", "op", "(input, target) → ℝ", "agnostic"

    def __call__(self, pred: P, target: T, /) -> Tensor: ...


class MetricOp[P, T = Container](ScoreOp[P, Tensor, [T]]):
    """A metric: how good a prediction is against its target, (input, target) → a number, reported and selected on,
    never differentiated (a loss stands in for it in training)."""
    group, family, form, side = "metric", "op", "(input, target) → ℝ", "agnostic"

    def __call__(self, pred: P, target: T, /) -> Tensor: ...


class ExtendOp[P, O = P, **R = []](Expr):
    """How a partial container P goes on: its options, its model, what its nodes keep. A P in, a P out (an unroll:
    the list it stands for)."""
    group, family, form, side = "extend", "op", "Tree → Tree", "agnostic"

    def __call__(self, p: P, /, *rest: R.args, **named: R.kwargs) -> O: ...


class ChooseOp(Expr):
    """A walk's step: from the tree expanded so far, the next (which edges to follow, which leaves to keep)."""
    group, family, form, side = "choose", "op", "Tree → next", "agnostic"

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


class SearchOp[O, **R = []](Expr):
    """What is built on looking up an index (index.search): the k elements nearest each query, put to use as an O."""
    group, family, form, side = "search", "op", "Index × element → Set", "agnostic"

    def __call__(self, index: Index, /, *rest: R.args, **named: R.kwargs) -> O: ...


class WalkOp[T = PartialTree[Any, Any], O = Path, **R = []](Expr):
    """Grow a tree and read the paths it walked: one path, a batch of them (beam search, n per root), or walks of a
    live policy in an environment."""
    group, family, form, side = "walk", "op", "Tree → Path", "agnostic"

    def __call__(self, x: T, /, *rest: R.args, **named: R.kwargs) -> O: ...


class RewriteOp[M, O = M, **R = []](Expr):
    """A model M seen another way: a view that reads its parameters and adds none (observe, patch, steer, compile),
    or a model built from it (a condition fixed, guidance). M stays as it was."""
    group, family, form, side = "rewrite", "op", "Model → Model′", "agnostic"

    def __call__(self, model: M, /, *rest: R.args, **named: R.kwargs) -> O: ...


class TrainSetting[A, B, **R = []](Expr):
    """A part of training that TrainCmd carries from step to step: an optimizer, a learning-rate schedule, parameter
    groups, a gradient-free update. A value, given to TrainCmd as a setting."""
    group, family, form, side = "train setting", "op", "a setting of TrainCmd", "agnostic"

    def __call__(self, x: A, /, *rest: R.args, **named: R.kwargs) -> B: ...


# ═══ Command groups ═══════════════════════════════════════════════════════════════════════════════
# A command is a statement: it makes new state and returns it, changes its argument (!) in place and returns None,
# or reads a whole dataset. State has a history (one version at a time), so a command is a line of its own in a
# script, never inside an expression, as a SQL write or CREATE INDEX sits at the top of a statement. A group is a
# class, for the catalog; its commands are functions (@cmd), and its __call__ is the form they all take.


class TrainCmd[X, **R = []](Stmt):
    """Fit an X to data, in place: a model by a loss's gradient, a closed form or an average, an estimator by its own
    rule."""
    group, family, form, side = "train", "cmd", "X! × …", "agnostic"

    def __call__(self, x: X, /, *rest: R.args, **named: R.kwargs) -> None: ...


class OpCmd[C, A, **R = []](Stmt):
    """An op over a whole dataset of C: a metric over every batch, a statistic, a map over every batch."""
    group, family, form, side = "op over a dataset", "cmd", "Dataset → a", "agnostic"

    def __call__(self, data: Dataset[C], /, *rest: R.args, **named: R.kwargs) -> A: ...


class CodecCmd[O, **R = []](Stmt):
    """Data in and out: a codec (raw data in a vocabulary, and back), fitting one, batches from memory."""
    group, family, form, side = "codec", "cmd", "… → Codec | Dataset", "agnostic"

    def __call__(self, *args: R.args, **named: R.kwargs) -> O: ...


class SaveLoadCmd[O, **R = []](Stmt):
    """A model's state to a file, and back."""
    group, family, form, side = "save / load", "cmd", "Model ⇄ file", "agnostic"

    def __call__(self, *args: R.args, **named: R.kwargs) -> O: ...


class CurateCmd[C, **R = []](Stmt):
    """Keep, drop, reorder or resample examples, looking at all of them (blocking): a sub-dataset of the one given, a
    Subset, which batches, iterates and logs which command chose it."""
    group, family, form, side = "partition", "cmd", "Indexed → Subset", "agnostic"

    def __call__(self, data: Indexed[C], /, *rest: R.args, **named: R.kwargs) -> Subset[C]: ...


class PartitionCmd[C, **R = []](Stmt):
    """Split a dataset into sub-datasets: a list of splits, each a tuple of parts (train and test, or train,
    validation and test), each part a Subset."""
    group, family, form, side = "partition", "cmd", "Indexed → splits of Subsets", "agnostic"

    def __call__(self, data: Indexed[C], /, *rest: R.args, **named: R.kwargs) -> tuple[tuple[Subset[C], ...], ...]: ...


class NetworkCmd[O, **R = []](Stmt):
    """Make a model, or set its weights directly: initialized, copied in, a frozen copy, a classical estimator."""
    group, family, form, side = "network", "cmd", "… → Model", "agnostic"

    def __call__(self, *args: R.args, **named: R.kwargs) -> O: ...


class DeployCmd[X, **R = []](Stmt):
    """Change a model's nodes in place, one at a time: quantize them, shard them, freeze them, add an adapter."""
    group, family, form, side = "deploy", "cmd", "Model!", "model"

    def __call__(self, x: X, /, *rest: R.args, **named: R.kwargs) -> None: ...


class IndexCmd[O, **R = []](Stmt):
    """Make an index or keep one up to date: an empty one, its structure learned, insert, delete, add to a buffer."""
    group, family, form, side = "index", "cmd", "… → Index | Index!", "agnostic"

    def __call__(self, *args: R.args, **named: R.kwargs) -> O: ...


# ═══ Misc: not placed yet ═════════════════════════════════════════════════════════════════════════


class MiscOp(Expr):
    """An op not placed in a group yet."""
    group, family, form, side = "misc", "misc", "not placed yet", "agnostic"

    def __call__(self, *args: Any, **named: Any) -> Any: ...


class MiscCmd(Stmt):
    """A command not placed in a group yet."""
    group, family, form, side = "misc", "misc", "not placed yet", "agnostic"

    def __call__(self, *args: Any, **named: Any) -> Any: ...


class Start[P, **R = []](MiscOp):
    """A partial container P to grow, from R: a tree for a walk, holes for a fill."""

    def __call__(self, *args: R.args, **named: R.kwargs) -> P: ...


class Order(MiscOp):
    """Which holes a fill fills next, and how far: a fill's schedule, from the holes and the model's prediction."""

    def __call__(self, holes: Holes[Any], pred: Prediction, /) -> Holes[Any]: ...


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# OPS (expressions) · values in, values out: nothing changes
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# ═══ Changing the container: ConvertOp, and ElementwiseOp one example at a time ═══════════════════


@dataclass(frozen=True)
class Patchify(ElementwiseOp[Grid, Grid]):
    """An image → a coarser grid of p×p patches, each one element (a reshape); a linear map after it is a patch
    embedding."""
    title = "Patching"
    size: int

    def __call__(self, x: Grid, /) -> Grid: ...


@dataclass(frozen=True)
class Flatten(ElementwiseOp[Grid, Seq]):
    """A grid → a sequence in raster order: the lattice is forgotten, learned positions say where each element was."""
    title = "Flattening"

    def __call__(self, x: Grid, /) -> Seq: ...


@dataclass(frozen=True)
class Concat(ConvertOp[Seq, Seq]):
    """Several sequences of the same width as one (image patches, then caption tokens): one network reads them all."""
    title = "Multimodal sequence"

    def __call__(self, *parts: Seq) -> Seq: ...


@dataclass(frozen=True)
class RandomFlip(ElementwiseOp[Grid, Grid]):
    """Mirror each image with probability p: its elements move, none changes."""
    title = "Data augmentation: random flip"
    p: float = 0.5

    def __call__(self, x: Grid, /) -> Grid: ...


@dataclass(frozen=True)
class RandomCrop(ElementwiseOp[Grid, Grid]):
    """Pad, and cut back at a random offset: a random translation."""
    title = "Data augmentation: random crop"
    padding: int = 2

    def __call__(self, x: Grid, /) -> Grid: ...


@dataclass(frozen=True)
class Transitions(ConvertOp[Path, Value]):
    """The steps of walked paths as a set of transitions (state, action, reward, next state, done, and the action's
    log-probability), their order dropped: what a replay buffer holds and RL losses read."""
    title = "Experience (transitions)"

    def __call__(self, path: Path, returns: Seq | None = None, /) -> Value: ...


@dataclass(frozen=True)
class PathTo(ConvertOp[PartialTree[Any, Any], Path, [Tensor]]):
    """The steps from the root to a leaf of a tree's known part: the result of a walk."""
    title = "A path from a tree"

    def __call__(self, tree: PartialTree[Any, Any], leaf: Tensor, /) -> Path: ...


@dataclass(frozen=True)
class FewShot(ElementwiseOp[Seq, Seq]):
    """Solved examples, then the query, as one prompt: the model adapts by reading them."""
    title = "In-context learning (few-shot prompts)"
    function, signature = "Concat", "Seq… → Seq"


# ═══ ElementwiseOp[A, B, **R = []]: example → example ═════════════════════════════════════════════


@dataclass(frozen=True)
class RoPE(ElementwiseOp[Tensor, Tensor, [Tensor]]):
    """Rotate pairs of query and key features by angles proportional to the position, so that attention depends only
    on relative offsets."""
    title = "Positional encoding: rotary (RoPE)"

    def __call__(self, x: Tensor, positions: Tensor, /) -> Tensor: ...


@dataclass(frozen=True)
class VectorQuantize(ElementwiseOp[Container, Container, [Tensor]]):
    """Each element → the id of its nearest codebook entry (real → classes), with a straight-through gradient."""
    title = "Vector quantization"

    def __call__(self, x: Container, codebook: Tensor, /) -> Container: ...


@dataclass(frozen=True)
class StraightThrough(ElementwiseOp[Tensor, Tensor, [Tensor]]):
    """Forward the hard value, backpropagate through the soft one: a gradient for a choice that has none."""
    title = "Straight-through estimator"
    side = "agnostic"

    def __call__(self, hard: Tensor, soft: Tensor, /) -> Tensor: ...


@dataclass(frozen=True)
class Condition(ElementwiseOp[Container, Container, [Value]]):
    """Attach a label to every element (its one-hot vector next to each element's values; a none label for guidance)."""
    title = "Conditioning"
    side = "agnostic"

    def __call__(self, x: Container, label: Value, /) -> Container: ...


@dataclass(frozen=True)
class ColorJitter(ElementwiseOp[Grid, Grid]):
    """Scale each image's brightness and contrast by random factors."""
    title = "Data augmentation: color jitter"
    side = "agnostic"
    strength: float = 0.2

    def __call__(self, x: Grid, /) -> Grid: ...


@dataclass(frozen=True)
class GaussianNoise(ElementwiseOp[Container, Container]):
    """x + σ·ε at every element."""
    title = "Data augmentation: additive noise"
    side = "agnostic"
    sigma: float = 0.05

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True)
class LabelSmoothing(ElementwiseOp[Value, Value]):
    """A class → a distribution over classes, (1 − ε)·one_hot + ε / n: never pushed to infinite confidence."""
    title = "Label smoothing"
    side = "agnostic"
    eps: float = 0.1

    def __call__(self, y: Value, /) -> Value: ...


@dataclass(frozen=True)
class Attribution(ElementwiseOp[Container, Container, [Predictor]]):
    """How much each input element pushed the output: the input times the output's gradient, on any differentiable
    model."""
    title = "Attribution (input × gradient)"
    side = "agnostic"

    def __call__(self, x: Container, model: Predictor, /) -> Container: ...


@dataclass(frozen=True)
class Chinchilla(MiscOp):
    """A compute budget → (parameters, tokens): C ≈ 6·N·D with D ≈ 20 tokens per parameter."""
    title = "Compute-optimal allocation (Chinchilla)"
    side = "agnostic"

    def __call__(self, compute: float, /) -> tuple[float, float]: ...


# ═══ ConvertOp: examples that read each other (mixing a batch) ════════════════════════════════════


@dataclass(frozen=True)
class Mixup(ConvertOp[tuple[Container, Value], tuple[Container, Value]]):
    """Each example blended with a random partner of the batch, labels by the same λ: the batch as a Set, paired at
    random."""
    title = "Data augmentation: mixup"
    side = "agnostic"
    alpha: float = 0.2

    def __call__(self, pair: tuple[Container, Value], /) -> tuple[Container, Value]: ...


@dataclass(frozen=True)
class Cutmix(ConvertOp[tuple[Grid, Value], tuple[Grid, Value]]):
    """A random box pasted from a partner image; the labels mix by its area."""
    title = "Data augmentation: cutmix"
    side = "agnostic"

    def __call__(self, pair: tuple[Grid, Value], /) -> tuple[Grid, Value]: ...


@dataclass(frozen=True)
class MeanBaseline(ConvertOp[Value, Value]):
    """Each return minus the batch's mean: an advantage with less variance and no bias."""
    title = "Baseline: the batch mean"
    side = "agnostic"

    def __call__(self, returns: Value, /) -> Value: ...


@dataclass(frozen=True)
class GroupAdvantage(ConvertOp[Value, Value]):
    """Each reward standardized within its group of n samples from one prompt: an advantage without a critic."""
    title = "GRPO (group-relative advantages)"
    side = "agnostic"
    n: int

    def __call__(self, rewards: Value, /) -> Value: ...


# ═══ Keeping and dropping: ConvertOp (examples), ElementwiseOp (positions) ════════════════════════


@dataclass(frozen=True)
class QualityFilter(ConvertOp[Container, Container, [Value]]):
    """Keep the examples of a batch scoring above a threshold (a classifier's, a verifier's, a perplexity). Keeping
    the best fraction needs every batch: keep_best."""
    title = "Data filtering"
    threshold: float

    def __call__[C: Container](self, x: C, scores: Value, /) -> C: ...


@dataclass(frozen=True)
class TokenDropout(ElementwiseOp[Seq, Seq]):
    """Drop a random fraction of the positions; the rest keep their order."""
    title = "Data augmentation: token dropout"
    p: float = 0.1

    def __call__(self, x: Seq, /) -> Seq: ...


# ═══ ReduceOp[C, A, **R = []]: Set / Seq → element; TrainSetting: parameter groups ════════════════


@dataclass(frozen=True)
class DecayGroups(TrainSetting[nn.Module, list[dict[str, Any]]]):
    """The parameters to decay (the weight matrices) apart from the rest (norms, biases, embeddings)."""
    title = "Weight decay (parameter groups)"
    weight_decay: float = 0.1

    def __call__(self, model: nn.Module, /) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class MuP(TrainSetting[nn.Module, list[dict[str, Any]]]):
    """Hidden matrices reweighted by base_width / width, so a learning rate tuned narrow carries over wide."""
    title = "Parameterization (μP)"
    width: int
    base_width: int

    def __call__(self, model: nn.Module, /) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class DiscountedReturn(ReduceOp[Path, Value]):
    """Σ γ^t·r_t along each path: what RL maximizes. A walk can't be differentiated through, so its gradient comes
    from scoring the path (reinforce)."""
    title = "Expected return (the RL objective)"
    gamma: float = 1.0

    def __call__(self, path: Path, /) -> Value: ...


@dataclass(frozen=True)
class BestOfN(ReduceOp[Path, Path, [Value]]):
    """The best-scoring of each group of n paths (scored by a verifier or a reward model)."""
    title = "Best-of-N with a verifier"
    n: int

    def __call__(self, paths: Path, scores: Value, /) -> Path: ...


@dataclass(frozen=True)
class MajorityVote(ReduceOp[Value, Value]):
    """The most frequent answer of each group of n samples."""
    title = "Self-consistency (majority vote)"
    n: int

    def __call__(self, answers: Value, /) -> Value: ...


@dataclass(frozen=True)
class ScalingLaw(ReduceOp[Seq, tuple[float, float], [Seq]]):
    """loss ≈ a·size^(−b), fitted on the logs."""
    title = "Scaling laws (power-law fit)"

    def __call__(self, sizes: Seq, losses: Seq, /) -> tuple[float, float]: ...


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

    def __call__(self, x: Temporal, /) -> Example: ...


@dataclass(frozen=True)
class Mask(ElementwiseOp[Container, Example]):
    """Random elements at level 1 ([MASK] for classes, 0 for real values): 15% is BERT, 75% MAE, a random ratio per
    example MaskGIT and masked diffusion."""
    title = "Self-supervised: masked prediction (BERT, MAE, MaskGIT)"
    ratio: float | None = None

    def __call__(self, x: Container, /) -> Example: ...


@dataclass(frozen=True)
class Noise(ElementwiseOp[Container, Example]):
    """Every element at one random level t (x_t = (1 − t)·x + t·ε): the target is the velocity, the noise or the
    clean data, rescalings of one another."""
    title = "Diffusion / score matching / flow matching"

    def __call__(self, x: Container, /) -> Example: ...


@dataclass(frozen=True)
class DiffusionForcing(ElementwiseOp[Temporal, Example]):
    """A random level for each element: next-token prediction and diffusion are its two extremes."""
    title = "Diffusion forcing"

    def __call__(self, x: Temporal, /) -> Example: ...


@dataclass(frozen=True)
class NextFrame(ElementwiseOp[Temporal[Grid], Example]):
    """The frames up to t as the input, the frames from t + 1 as the target: shift, on the frames of a video."""
    title = "Self-supervised: future-frame prediction"

    def __call__(self, x: Temporal[Grid], /) -> Example: ...


@dataclass(frozen=True)
class Reconstruction(ElementwiseOp[Container, Example]):
    """Nothing hidden; the target is the input itself, so the model's bottleneck is what makes it hard."""
    title = "Reconstruction (autoencoder)"

    def __call__(self, x: Container, /) -> Example: ...





@dataclass(frozen=True)
class SFT(ElementwiseOp[Temporal, Example]):
    """shift, with only the response as targets: the prompt is read, never predicted."""
    title = "Instruction tuning / SFT"
    prompt_len: int

    def __call__(self, x: Temporal, /) -> Example: ...






# ═══ ScoreOp[P, O = Tensor, **R = []]: element → scalar ═══════════════════════════════════════════


@dataclass(frozen=True)
class Objective(ScoreOp[nn.Module, Tensor, ...]):
    """The loss of a model on a batch: split it into an Example with a data op (NextToken, Mask, Noise, …), predict
    from the input, score with the loss the target picks. With no split, the batch is (input, target) already."""
    title = "Objective (a split, then its loss)"
    split: Callable[..., Example] | None = None

    def __call__(self, model: nn.Module, /, *batch: Any) -> Tensor: ...


@dataclass(frozen=True)
class Loss(LossOp[Prediction]):
    """−log p(target), chosen by what the target holds: classes → cross-entropy · bits → BCE · real → squared error ·
    distribution → KL · record → the sum of its fields' losses."""
    title = "Loss = negative log-likelihood of the target"

    def __call__(self, pred: Prediction, target: Container, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class CrossEntropy(LossOp[Tensor]):
    """Classes, or a distribution over them (soft labels)."""
    title = "Cross-entropy"

    def __call__(self, logits: Tensor, target: Container, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class BinaryCrossEntropy(LossOp[Tensor]):
    """Bits."""
    title = "Binary cross-entropy"

    def __call__(self, logits: Tensor, target: Container, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class Hinge(LossOp[Tensor, Value]):
    """max(0, margin − y·f(x)) for labels ±1 (for classes: the margin over the best wrong class): a support vector
    machine is a linear layer trained with it (on RandomFourierFeatures for a kernel SVM)."""
    title = "Hinge loss (SVM)"
    margin: float = 1.0

    def __call__(self, scores: Tensor, target: Value, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class MSE(LossOp[Tensor]):
    """Real values: a unit Gaussian's negative log-likelihood, up to a constant."""
    title = "Squared error"

    def __call__(self, pred: Tensor, target: Container, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class KL(LossOp[Dist, Dist]):
    """A distribution against a reference (a prior, a reference policy)."""
    title = "KL divergence"

    def __call__(self, pred: Dist, target: Dist, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class MultiTaskLoss(LossOp[Prediction]):
    """A record: one loss per field, each chosen by what the field holds, summed."""
    title = "Multi-task training"

    def __call__(self, pred: Prediction, target: Container, weight: Tensor | None = None, /) -> Tensor: ...


@dataclass(frozen=True)
class LogProb(ScoreOp[Prediction, Value, [Container]]):
    """log p(x) for each element under a prediction, unreduced: what losses and estimators are built from."""
    title = "Log-probability"

    def __call__(self, pred: Prediction, x: Container, /) -> Value: ...


@dataclass(frozen=True)
class PathLogProb(ScoreOp[PartialTree[Any, Any], Value, [Path]]):
    """Σ log options(node)(edge) along a path; on the data's own path, −1/length of it is the next-token loss."""
    title = "Teacher forcing (the log-probability of a path)"

    def __call__(self, tree: PartialTree[Any, Any], path: Path, /) -> Value: ...


@dataclass(frozen=True)
class SequenceLogProb(ScoreOp[Predictor, Value, [Temporal]]):
    """log p(x[start:] | the rest before it), per sequence: teacher forcing on whole sequences, in one pass."""
    title = "Sequence log-probability"
    start: int = 1

    def __call__(self, model: Predictor, x: Temporal, /) -> Value: ...


@dataclass(frozen=True)
class InfoNCE(LossOp[Value, Value]):
    """Which b goes with each a, among the batch: cross-entropy over similarities, the matching pair as the class."""
    title = "Contrastive (InfoNCE / CLIP)"
    temperature: float = 0.07

    def __call__(self, a: Value, b: Value, /) -> Tensor: ...


@dataclass(frozen=True)
class BradleyTerry(LossOp[Value, Value]):
    """−log σ(r(chosen) − r(rejected)): the likelihood that the preferred answer wins."""
    title = "Reward models (Bradley–Terry)"

    def __call__(self, chosen: Value, rejected: Value, /) -> Tensor: ...


@dataclass(frozen=True)
class DPO(ScoreOp[nn.Module, Tensor, ...]):
    """The loss of (policy, chosen, rejected): Bradley–Terry on β·(the policy's log-ratio to the reference, chosen
    minus rejected). Preferences as classification: no reward model, no walk."""
    title = "Preferences (DPO)"
    reference: Predictor
    beta: float = 0.1

    def __call__(self, model: nn.Module, /, *batch: Any) -> Tensor: ...


@dataclass(frozen=True)
class KLPenalty(ScoreOp[Value, Value, [Value, Value]]):
    """The reward, minus how far the policy has moved from a reference: use it as the return."""
    title = "KL-regularized reward (RLHF)"
    beta: float = 0.1

    def __call__(self, reward: Value, LogProb: Value, ref_log_prob: Value, /) -> Value: ...


@dataclass(frozen=True)
class ELBO(ScoreOp[Model[Container, Dist], Tensor, [Model[Tensor, Prediction], Container]]):
    """The reconstruction from a latent drawn from the posterior (rsample: reparameterization), plus KL(posterior ‖ prior)."""
    title = "VAE (evidence lower bound)"

    def __call__(self, encoder: Model[Container, Dist], decoder: Model[Tensor, Prediction], x: Container, /) -> Tensor: ...


@dataclass(frozen=True)
class GAN(ScoreOp[Model[Tensor, Container], tuple[Tensor, Tensor], [Predictor, Container, Tensor]]):
    """The discriminator tells real from generated; the generator wants its samples called real. Two scores, for two
    players (alternate their steps)."""
    title = "GAN (two players)"

    def __call__(self, generator: Model[Tensor, Container], discriminator: Predictor, real: Container, z: Tensor, /) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class FlowLogProb(ScoreOp[Container, Value, [list[Any]]]):
    """The exact log-likelihood through invertible maps (change of variables)."""
    title = "Normalizing flows"
    side = "model"

    def __call__(self, x: Container, transforms: list[Any], /) -> Value: ...


@dataclass(frozen=True)
class Reinforce(ScoreOp[Path, Tensor, [Value]]):
    """−E[log p(path)·A]: a walked path's log-probability, weighted by how much better than usual it went."""
    title = "Policy gradients (REINFORCE)"

    def __call__(self, path: Path, advantage: Value, /) -> Tensor: ...


@dataclass(frozen=True)
class PPO(ScoreOp[Value, Tensor, [Value, Value]]):
    """The policy gradient with the ratio π / π_old clipped: it stops pushing once the policy has moved far."""
    title = "PPO clipped surrogate"
    clip: float = 0.2

    def __call__(self, LogProb: Value, old_log_prob: Value, advantage: Value, /) -> Tensor: ...


@dataclass(frozen=True)
class Pathwise(ScoreOp[Dist, Tensor, [Model[Tensor, Tensor]]]):
    """−E[Q(a)] with a = rsample(): differentiated through the sample into a learned critic (DDPG, SAC)."""
    title = "Pathwise estimator (through a critic)"

    def __call__(self, policy: Dist, critic: Model[Tensor, Tensor], /) -> Tensor: ...


@dataclass(frozen=True)
class EntropyBonus(ScoreOp[Dist]):
    """−α·H(options): keeps the policy exploring."""
    title = "Maximum-entropy RL (entropy bonus)"
    alpha: float = 0.01

    def __call__(self, options: Dist, /) -> Tensor: ...


@dataclass(frozen=True)
class MAML(ScoreOp[nn.Module, Tensor, [Callable[..., Tensor], Container, Container]]):
    """Bilevel: the query loss of the weights after an inner step (an unroll) on the support set, differentiated through."""
    title = "Meta-learning (MAML)"

    def __call__(self, model: nn.Module, objective: Callable[..., Tensor], support: Container, query: Container, /) -> Tensor: ...


@dataclass(frozen=True)
class Accuracy(MetricOp[Tensor]):
    """Reported and selected on, never differentiated: a loss stands in for it in training."""
    title = "Metrics (accuracy)"

    def __call__(self, pred: Tensor, target: Container, /) -> Tensor: ...


@dataclass(frozen=True)
class RetrievalAccuracy(MetricOp[Value, Value]):
    """How often each a is closest to its own b among the batch (matching images to captions)."""
    title = "Retrieval accuracy"

    def __call__(self, a: Value, b: Value, /) -> Tensor: ...


@dataclass(frozen=True)
class Grad(ScoreOp[Tensor, Tensor]):
    """The gradient of any score."""
    title = "Backpropagation / autodiff"
    function, signature = "torch.autograd", "ℝ → ∇"


# ═══ MiscOp: where a walk or a fill starts ════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Blank(Start[Holes[Container], [Container]]):
    """Every element unknown: all [MASK] for classes, pure noise for real values."""
    title = "Blank (where generation starts)"

    def __call__[C: Container](self, like: C, /) -> Holes[C]: ...


@dataclass(frozen=True)
class LMTree(Start[PartialTree[Temporal, Tensor], [Predictor, Temporal]]):
    """A node is a sequence (Holes: known up to its end), its options the next-token distribution, an edge appends."""
    title = "An LM as a tree"

    def __call__(self, model: Predictor, prompt: Temporal, /) -> PartialTree[Temporal, Tensor]: ...


@dataclass(frozen=True)
class EnvTree(Start[PartialTree[Any, Tensor], [Environment]]):
    """A node is a state, its options the policy's actions (uniform with none), an edge leads where the environment
    steps to, with a reward and whether it ended."""
    title = "MDP (an environment as a tree)"

    def __call__(self, env: Environment, policy: Predictor | None = None, /) -> PartialTree[Any, Tensor]: ...


# ═══ ElementwiseOp: Fill; MiscOp: its order ═══════════════════════════════════════════════════════


@dataclass(frozen=True)
class Fill(ElementwiseOp[Holes[Any], Container, [Predictor, Schedule]]):
    """Repeatedly predict the holes and lower their levels as the order decides (generation, inpainting,
    denoising), until every level is 0. With levels in (0, 1), what the model predicts is the flow back to the data.
    steps is how many predictions. Holes are a sequence of masks and one of elements: a sequence in, a sequence out."""
    title = "Fill"
    state = "Holes[C] — the levels fall, as the order decides"
    steps: int

    def __call__[C: Container](self, holes: Holes[C], model: Predictor, order: Schedule, /) -> C: ...


@dataclass(frozen=True)
class LeftToRight(Order):
    """Fill the first hole: one element at a time, in order (the holes view of decoding; walk gives the tree view)."""
    title = "Autoregressive order"
    state = "Holes[C] — known up to i"

    def __call__(self, holes: Holes[Any], pred: Prediction, /) -> Holes[Any]: ...


@dataclass(frozen=True)
class MostConfident(Order):
    """Fill the holes the model is surest of, more each step (a cosine schedule), until none is left."""
    title = "Unmasking (MaskGIT, masked diffusion)"
    state = "Holes[C] — some holes at 1, the rest known"

    def __call__(self, holes: Holes[Any], pred: Prediction, /) -> Holes[Any]: ...


@dataclass(frozen=True)
class AllAtOnce(Order):
    """Lower every level by one step along the predicted velocity (Euler): noise, undone."""
    title = "Sampling a flow (diffusion)"
    state = "Holes[C] — every element at level t"

    def __call__(self, holes: Holes[Any], pred: Prediction, /) -> Holes[Any]: ...


@dataclass(frozen=True)
class PerElement(Order):
    """Each element follows its own schedule (the near future clean, the far future noisy): between LeftToRight and together."""
    title = "Diffusion forcing sampling"
    state = "Holes[C] — a level for each element"

    def __call__(self, holes: Holes[Any], pred: Prediction, /) -> Holes[Any]: ...


# ═══ WalkOp[T, O, **R = []]: Tree → Path ══════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Walk(WalkOp[PartialTree[Any, Any], Path, [Chooser]]):
    """Grow the known part of a tree from its roots, steps times, a chooser deciding which edges to follow and
    which leaves to keep; then the path to a kept leaf. Sampling, greedy decoding, beam search, best-of-N and RL
    rollouts are walks with different choosers."""
    title = "Walk"
    state = "PartialTree — its known part, grown by the chooser"
    steps: int

    def __call__(self, tree: PartialTree[Any, Any], choose: Chooser, /) -> Path: ...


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

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Greedy(ChooseOp):
    """Expand each kept leaf by its likeliest edge."""
    title = "Greedy decoding"
    state = "PartialTree — one leaf per root"

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Beam(ChooseOp):
    """Expand every kept leaf; keep the k likeliest children of each root."""
    title = "Beam search"
    state = "k leaves per root and their log-probabilities"
    k: int

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class NPaths(ChooseOp):
    """n paths from each root side by side, each grown by its own chooser: n samples per prompt (best-of-N, GRPO)."""
    title = "Several paths per root (best-of-N, groups)"
    state = "n independent leaves per root"
    n: int
    choose: Chooser

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TeacherForcing(ChooseOp):
    """Expand each leaf by the next given edge: scoring the path walked is teacher forcing."""
    title = "Teacher forcing (walking the data's path)"
    state = "one leaf per root, on the data's path"
    edges: Seq

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Speculative(ChooseOp):
    """The draft walks k edges ahead greedily, the tree's model checks them in one pass, the agreeing prefix is kept:
    greedy decoding, in fewer of the big model's passes."""
    title = "Speculative decoding"
    state = "the accepted leaf, and a draft model's guesses past it"
    draft: PartialTree[Any, Any]
    k: int = 4

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


# ═══ ExtendOp: the list a PartialSeq stands for ═══════════════════════════════════════════════════


@dataclass(frozen=True)
class Unroll(ExtendOp[PartialSeq[Any], list[Any]]):
    """The list a PartialSeq stands for: start, step(start), step(step(start)), … steps of them."""
    title = "Unroll"
    state = "S — any state"
    steps: int

    def __call__(self, seq: PartialSeq[Any], /) -> list[Any]: ...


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
    energy: Predictor
    step_size: float = 0.01

    def __call__(self, state: Container, /) -> Container: ...


@dataclass(frozen=True)
class EvolutionStrategy(TrainSetting[Dist, Dist]):
    """Draw a population (a Set of parameters) from the search distribution, score them, move it toward the better
    ones: it works when nothing is differentiable (CMA-ES keeps a covariance too)."""
    title = "Evolution strategies (no gradient)"
    state = "a search distribution over the parameters"
    fitness: Callable[[Tensor], Tensor]
    population: int = 32

    def __call__(self, state: Dist, /) -> Dist: ...


# ═══ ExtendOp[P, O, **R = []]: Tree → Tree; RewriteOp: conditions and guidance ════════════════════


@dataclass(frozen=True)
class Temperature(ExtendOp[PartialTree[Any, Any]]):
    """The options' logits divided by t: below 1 sharper (toward greedy), above 1 flatter."""
    title = "Sampling temperature"
    t: float

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TopK(ExtendOp[PartialTree[Any, Any]]):
    """Only the k likeliest edges stay possible."""
    title = "Top-k sampling"
    k: int

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class TopP(ExtendOp[PartialTree[Any, Any]]):
    """Only the likeliest edges whose probabilities add up to p stay possible."""
    title = "Top-p (nucleus) sampling"
    p: float

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class Given(RewriteOp[Predictor, Predictor, [Value | None]]):
    """A conditional model with its condition fixed (None: no condition): the two models guidance mixes."""
    title = "A condition, fixed"

    def __call__(self, model: Predictor, condition: Value | None, /) -> Predictor: ...


@dataclass(frozen=True)
class CFG(RewriteOp[Predictor, Predictor, [Predictor]]):
    """u + w·(c − u): extrapolate from the unconditional prediction toward the conditional one, for a tree's options or
    a fill's model."""
    title = "Classifier-free guidance"
    w: float

    def __call__(self, cond: Predictor, uncond: Predictor, /) -> Predictor: ...


@dataclass(frozen=True)
class EpsilonGreedy(ExtendOp[PartialTree[Any, Any]]):
    """With probability ε a uniform edge, else the likeliest."""
    title = "Exploration vs exploitation (ε-greedy)"
    eps: float

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class ToolUse(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any], [Callable[[Any], Tensor]]]):
    """When a walk emits the call token, follow writes the tool's answer (a calculator, a search, an interpreter)."""
    title = "Tool use"
    call: int

    def __call__(self, tree: PartialTree[Any, Any], tool: Callable[[Any], Tensor], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class KVCache(ExtendOp[PartialTree[Any, Any]]):
    """The tree's known nodes keep what the model computed for them, so expanding a node costs one position."""
    title = "KV caching"
    state = "each known node keeps its keys and values"

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class WorldModel(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any], [Model[Container, Container]]]):
    """The environment's follow (and reward, done) replaced by a learned model of them: walks, searches and plans in
    imagination (Dreamer, MuZero)."""
    title = "World models (a learned follow)"

    def __call__(self, tree: PartialTree[Any, Any], world: Model[Container, Container], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class MPC(ExtendOp[PartialTree[Any, Any]]):
    """Options that look ahead: random action sequences simulated in a world, all the probability on the first action
    of the best."""
    title = "Planning (random shooting / MPC)"
    state = "the random plans tried from each node"
    horizon: int = 5
    samples: int = 64

    def __call__(self, tree: PartialTree[Any, Any], world: PartialTree[Any, Any] | None = None, /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class MCTS(ExtendOp[PartialTree[Any, Any]]):
    """Options improved by search: grow a tree by PUCT (the options as priors), back up rewards and values, return the
    visit counts. Walk it to search; train toward it to amortize the search (AlphaZero)."""
    title = "MCTS (tree search)"
    state = "a search tree per node: priors, visit counts, values"
    simulations: int = 64
    two_player: bool = False

    def __call__(self, tree: PartialTree[Any, Any], /) -> PartialTree[Any, Any]: ...


@dataclass(frozen=True)
class CFGDropout(RewriteOp[Predictor]):
    """The condition dropped with probability p while training, so one model is both conditional and unconditional."""
    title = "Classifier-free guidance training"
    p: float = 0.1

    def __call__(self, model: Predictor, /) -> Predictor: ...


@dataclass(frozen=True)
class KNNLM(ExtendOp[PartialTree[Any, Any], PartialTree[Any, Any], [Index, Predictor]]):
    """Options mixed with the next tokens of the k nearest stored contexts: an LM that can look things up."""
    title = "kNN-LM (a memory of contexts)"
    weight: float = 0.25

    def __call__(self, tree: PartialTree[Any, Any], memory: Index, embed: Predictor, /) -> PartialTree[Any, Any]: ...


# ═══ SearchOp[O, **R = []]: Index × element → Set ═════════════════════════════════════════════════


@dataclass(frozen=True)
class Retrieve(SearchOp[Temporal, [Set, Temporal, Predictor]]):
    """The k documents nearest the query's embedding, put in front of it as one prompt (then walk the LM's tree)."""
    title = "Retrieval-augmented generation (retrieve)"
    k: int = 4

    def __call__(self, index: Index, documents: Set, query: Temporal, embed: Predictor, /) -> Temporal: ...


@dataclass(frozen=True)
class HardNegatives(SearchOp[Set, [Value, Value]]):
    """The nearest elements that are not the match: harder negatives for a contrastive loss."""
    title = "Hard-negative mining"
    k: int = 8

    def __call__(self, index: Index, queries: Value, positives: Value, /) -> Set: ...


@dataclass(frozen=True)
class KNN(SearchOp[Prediction, [Value, Value]]):
    """k-nearest-neighbour prediction: each query's k nearest stored examples (index.search), their labels voted
    (classes) or averaged (real values), weighted by distance. Nothing to fit: insert the examples, then ask."""
    title = "k-nearest neighbours (classification, regression)"
    k: int = 5

    def __call__(self, index: Index, queries: Value, labels: Value, /) -> Prediction: ...


# ═══ RewriteOp[M, O, **R = []]: Model → Model′ ════════════════════════════════════════════════════


@dataclass(frozen=True)
class Observe(RewriteOp[nn.Module, nn.Module, [nn.Module]]):
    """A model that returns what one of its modules computed: the activations probes, SAEs and circuits study."""
    title = "Reading activations"

    def __call__(self, model: nn.Module, at: nn.Module, /) -> nn.Module: ...


@dataclass(frozen=True)
class Patch(RewriteOp[nn.Module, nn.Module, [nn.Module, Callable[[Tensor], Tensor]]]):
    """A model with one module's output replaced (by another input's activations): which components carry a behaviour?"""
    title = "Activation patching (circuits)"

    def __call__(self, model: nn.Module, at: nn.Module, replace: Callable[[Tensor], Tensor], /) -> nn.Module: ...


@dataclass(frozen=True)
class Steer(RewriteOp[nn.Module, nn.Module, [nn.Module, Tensor]]):
    """α·direction added to one module's output: features are directions, and moving along one changes the behaviour."""
    title = "Steering along a direction"
    alpha: float = 1.0

    def __call__(self, model: nn.Module, at: nn.Module, direction: Tensor, /) -> nn.Module: ...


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
    """Any torch module as a layer: Layer(nn.Linear(64, 10)), Layer(nn.Conv2d(3, 64, 3)), Layer(nn.GRU(64, 64)). A
    linear model is Layer(nn.LazyLinear(n)): linear or logistic regression by the loss its target picks, an SVM with
    Hinge, closed form with least_squares."""
    title = "A torch layer (any nn.Module)"
    module: nn.Module

    def __call__(self, x: Any, /) -> Any: ...


@dataclass(frozen=True, eq=False)
class Network(LayerOp[Container, Prediction]):
    """embed → position → [aggregate, MLP] × depth → pool → readout, each slot chosen from the input type (at the first
    call) and the target's (Embed, AutoAggregate, Pool, Readout); mixer and mlp replace a slot's choice with a layer
    (a scan, experts)."""
    title = "Network (each layer chosen by the types)"
    target: Any
    d: int = 64
    depth: int = 2
    mixer: LayerOp[Any, Any] | None = None
    mlp: LayerOp[Any, Any] | None = None

    def __call__(self, x: Container, /) -> Prediction: ...


@dataclass(frozen=True, eq=False)
class Encoder(LayerOp[Container, Value]):
    """A network from any container to one vector per example: the towers of CLIP, a reward model, a critic."""
    title = "Embedding models (a container to one vector)"
    dim: int

    def __call__(self, x: Container, /) -> Value: ...


@dataclass(frozen=True, eq=False)
class Embed(LayerOp[Container, Container]):
    """By what the elements hold: classes → a row of a lookup table (one more for [MASK]); real values → a linear map."""
    title = "Embeddings"
    d: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class Readout(LayerOp[Container, Prediction]):
    """By what the target holds: a logit per class, a value per real number, one readout per field of a record."""
    title = "Readout"
    target: Any
    d: int

    def __call__(self, h: Container, /) -> Prediction: ...


@dataclass(frozen=True, eq=False)
class LearnedPositions(LayerOp[Container, Container]):
    """A learned vector added at each position of every Seq level (Temporal, Spatial: a Grid has two); a Set, a Graph
    or a Tree gets none."""
    title = "Positional encoding: learned"
    d: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class SinusoidalPositions(LayerOp[Container, Container]):
    """Fixed sin/cos features of each position at geometrically spaced frequencies, added."""
    title = "Positional encoding: sinusoidal"
    d: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class MoE(LayerOp[Container, Container]):
    """A router sends each element to its top-k experts (MLPs) and sums their gate-weighted outputs."""
    title = "Mixture of experts"
    d: int
    experts: int = 8
    k: int = 2

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class Autoencoder(LayerOp[Container, Container]):
    """encode to a smaller container (fewer positions, few channels), decode back: the latent must keep what matters,
    and generation can happen there (latent diffusion). Its .encode and .decode are the two halves."""
    title = "Latent space / bottleneck"
    latent: int

    def __call__(self, x: Container, /) -> Container: ...

    def encode(self, x: Container, /) -> Container: ...

    def decode(self, z: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class SAE(LayerOp[Container, Container]):
    """Activations → a wide, sparse code → activations, trained by reconstruction plus an L1 penalty: each code unit
    tends to be one feature."""
    title = "Sparse autoencoders (superposition)"
    d: int
    features: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class RandomFourierFeatures(LayerOp[Value, Value]):
    """Random Fourier features of a shift-invariant kernel (RBF by default): a linear layer on them is a kernel machine,
    so kernel ridge regression is least_squares on it and a kernel SVM is Hinge on it."""
    title = "Kernel methods (random features)"
    features: int = 1024
    bandwidth: float = 1.0

    def __call__(self, x: Value, /) -> Value: ...


@dataclass(frozen=True, eq=False)
class Residual(LayerOp[Container, Container]):
    """h + f(norm h): the layer edits the stream instead of replacing it."""
    title = "Residual connections"
    f: nn.Module

    def __call__(self, h: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class AutoAggregate(LayerOp[Container, Container]):
    """What each element reads, level by level of the container: Graph, Tree → message passing · causal Temporal →
    causal attention (a selective scan when long) · Spatial (a large Grid) → convolution · several levels → axial ·
    else attention over all."""
    title = "Choosing the aggregation from the container"
    d: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class SSM(LayerOp[Seq, Seq]):
    """A linear recurrence whose coefficients come from the input (S4, Mamba, linear attention): every earlier element
    read, in linear time."""
    title = "State-space models / linear recurrences"
    state = "s_t = a_t·s_{t−1} + b_t, run as a parallel scan"
    d: int

    def __call__(self, x: Seq, /) -> Seq: ...


@dataclass(frozen=True, eq=False)
class GNN(LayerOp[Graph, Graph]):
    """Each node reads its own features and the mean along its incoming edges; in a tree, children pass up to parents."""
    title = "Message passing (GNN)"
    d: int

    def __call__(self, x: Graph, /) -> Graph: ...


@dataclass(frozen=True, eq=False)
class Axial(LayerOp[Container, Container]):
    """One aggregation per level of a nested container (a video's frames, then its rows, then its columns), the other
    levels as batch; summed."""
    title = "Axial (nested structures)"
    d: int

    def __call__(self, x: Container, /) -> Container: ...


@dataclass(frozen=True, eq=False)
class UNet(LayerOp[Grid, Grid]):
    """Down to a coarse grid and back up, with skip connections: each element reads a wide neighbourhood."""
    title = "Encoder–decoder hierarchy (U-Net)"
    d: int
    levels: int = 2

    def __call__(self, x: Grid, /) -> Grid: ...


@dataclass(frozen=True, eq=False)
class RetrievalAttention(LayerOp[tuple[Container, Index], Container]):
    """Each element reads the k nearest entries of an external memory (an Index), softmax-weighted."""
    title = "Retrieval (attention over a memory)"
    k: int

    def __call__(self, x: tuple[Container, Index], /) -> Container: ...


@dataclass(frozen=True, eq=False)
class Pool(LayerOp[Container, Value]):
    """A container's features → one vector per example: a causal Temporal keeps its last position, the one that read
    everything; anything else, the mean."""
    title = "Pooling (mean / last position)"

    def __call__(self, x: Container, /) -> Value: ...



# ══════════════════════════════════════════════════════════════════════════════════════════════════
# COMMANDS (statements) · making new state, changing it in place (!), or reading a whole dataset
# ══════════════════════════════════════════════════════════════════════════════════════════════════
# A command is a function, marked @cmd with its group: its positional parameters take the data, its keyword-only ones
# are its settings, and it runs when it is called. One that returns None changes its first argument in place (!).

# ═══ CodecCmd: codecs ═════════════════════════════════════════════════════════════════════════════


@cmd(CodecCmd, "Tokenization (BPE, SentencePiece, bytes)")
def tokenizer(*, kind: str = "bpe", vocab: int = 32000) -> Codec[list[str], Temporal]:
    """Text ⇄ a sequence of ids, built empty: BPE merges, fitted to a corpus by fit_codec (bytes alone: a fixed
    vocabulary of 256, nothing to fit). The tokenizer decides the content type: Temporal of classes(vocab)."""
    ...


@cmd(CodecCmd, "Image tokenizer (VQ-VAE, VQGAN)")
def image_tokenizer(images: Grid, /, *, codes: int = 1024) -> Codec[Grid, Grid]:
    """An image ⇄ a coarser grid of codebook ids: an encoder, vector quantization, a decoder, trained to reconstruct."""
    ...


@cmd(CodecCmd, "Audio codec (EnCodec, residual quantization)")
def audio_codec(audio: Temporal, /, *, codebooks: int = 8, codes: int = 1024) -> Codec[Temporal, Temporal[Seq]]:
    """A waveform ⇄ frames of codebook ids (a Temporal of Seqs): each codebook quantizes what the previous ones left
    (residual VQ)."""
    ...


# ═══ IndexCmd: an empty index; MiscCmd: an empty buffer ═══════════════════════════════════════════


@cmd(IndexCmd, "Index (an empty one)")
def new_index(like: Value, /, *, kind: str = "flat") -> Index:
    """An empty index for vectors like these (their size): flat (exact), IVF (clusters), HNSW (a neighbour graph), PQ
    (compressed codes), LSH (hash buckets), inverted (BM25), sum tree (by priority). Commands train and fill it."""
    ...


@cmd(MiscCmd, "Replay buffer (empty)")
def replay_buffer(*, size: int, priority: bool = False) -> Buffer[Any]:
    """An empty buffer of at most size examples, read by sampling (uniformly, or by priority); extend fills it."""
    ...


# ═══ NetworkCmd: … → Model ════════════════════════════════════════════════════════════════════════


@cmd(NetworkCmd, "Frozen copy (reference / target network)")
def frozen_copy[M: nn.Module](model: M, /) -> M:
    """A copy that no longer trains: DPO's and RLHF's reference, DQN's target network."""
    ...


# ═══ SaveLoadCmd: Model ⇄ file ════════════════════════════════════════════════════════════════════


@cmd(SaveLoadCmd, "Save (a checkpoint)")
def save(model: nn.Module, path: str, /) -> str:
    """Write a model's state (its state_dict: parameters and buffers) to a file, and return the path written."""
    ...


@cmd(SaveLoadCmd, "Load (a checkpoint)")
def load(model: nn.Module, path: str, /) -> None:
    """Read a file save wrote into a model of the same architecture, in place (load_state_dict)."""
    ...


# ═══ NetworkCmd: classical models (scikit-learn) ══════════════════════════════════════════════════
# The classical models, by the estimators that make them: each is sklearn with a name, sklearn(estimator=…) all the same.


@cmd(NetworkCmd, "scikit-learn estimator")
def sklearn[E: Estimator](*, estimator: E) -> SkModel[E]:
    """Make a classical model from a scikit-learn estimator, or anything with its API (xgboost, lightgbm, umap): a
    fresh copy each call, so each is a model of its own. fit_estimator fits it; then its predict, predict_proba,
    transform, … are expressions on batches."""
    return SkModel(copy.deepcopy(estimator))


@cmd(NetworkCmd, "Decision trees, random forests, gradient boosting",
     function="sklearn.ensemble.HistGradientBoostingClassifier / Regressor, RandomForestClassifier, sklearn.tree.DecisionTreeClassifier, xgboost, lightgbm")
def trees(*, estimator: Estimator) -> SkModel[Estimator]:
    """Decision trees on feature vectors: one (CART), many on bootstrap samples averaged (a random forest), or each
    fitted to the errors of the ones before it (gradient boosting). Classifier or regressor, by the estimator."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "Support vector machines (kernel SVM)", function="sklearn.svm.SVC, SVR")
def svm(*, estimator: Estimator) -> SkModel[Estimator]:
    """The widest-margin separator in a kernel's feature space (a linear one is a linear layer with Hinge)."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "Naive Bayes", function="sklearn.naive_bayes.GaussianNB, MultinomialNB")
def naive_bayes(*, estimator: Estimator) -> SkModel[Estimator]:
    """A generative classifier whose features are independent given the class: counts or one Gaussian per feature."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "Gaussian processes", function="sklearn.gaussian_process.GaussianProcessRegressor, GaussianProcessClassifier")
def gaussian_process(*, estimator: Estimator) -> SkModel[Estimator]:
    """A distribution over functions, set by a kernel: a prediction and its uncertainty, from every training example."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "k-means", function="sklearn.cluster.KMeans, MiniBatchKMeans")
def kmeans(*, estimator: Estimator) -> SkModel[Estimator]:
    """k centroids, each example to its nearest and each centroid to the mean of its examples, until nothing moves;
    predict gives a new example's cluster."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "Mixture models (GMM, EM)", function="sklearn.mixture.GaussianMixture, BayesianGaussianMixture")
def gmm(*, estimator: Estimator) -> SkModel[Estimator]:
    """k weighted Gaussians fitted by expectation–maximization: a density, and soft clusters by responsibility."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "PCA (dimensionality reduction)", function="sklearn.decomposition.PCA, IncrementalPCA, TruncatedSVD")
def pca(*, estimator: Estimator) -> SkModel[Estimator]:
    """A linear map onto the directions of most variance; transform projects onto them."""
    return sklearn(estimator=estimator)


@cmd(NetworkCmd, "Standardization (feature scaling)", function="sklearn.preprocessing.StandardScaler, MinMaxScaler, RobustScaler")
def standardize(*, estimator: Estimator) -> SkModel[Estimator]:
    """Each feature shifted and scaled (to mean 0 and variance 1, or into a range), by statistics of the training data
    only, so that the validation and test data are scaled as it was."""
    return sklearn(estimator=estimator)


# ═══ TrainCmd: X! × …; CodecCmd: fitting a codec ══════════════════════════════════════════════════


@cmd(TrainCmd, "Training")
def train(model: nn.Module, objective: Callable[..., Tensor], data: Dataset[Any], valid: Dataset[Any] | None = None, /, *,
          steps: int, optimizer: Scan[Tensor, Any, Tensor] = Optimizer(), schedule: Scan[int, int, float] | None = None,
          max_grad_norm: float | None = 1.0, precision: torch.dtype | None = None, patience: int | None = None,
          every: int = 100) -> None:
    """Descend the objective over the dataset's batches: each step, objective(model, *batch) (under autocast to
    precision), its gradient (clipped to max_grad_norm), the optimizer's update of the parameters, in place, at the
    schedule's rate. In training mode only here, so a forward's own effects (BatchNorm statistics) are training's
    too. Given valid and patience, every `every` steps the objective's mean on valid is checked, and training ends
    early once it has not improved for `patience` checks. Reinforcement learning has a loop of its own: train_rl."""
    ...


@cmd(TrainCmd, "Training (reinforcement learning)")
def train_rl(policy: nn.Module, env: Environment, objective: Callable[..., Tensor], /, *, steps: int, horizon: int = 200,
             walks: int = 16, buffer: int | None = None, optimizer: Scan[Tensor, Any, Tensor] = Optimizer(),
             max_grad_norm: float | None = 1.0) -> None:
    """Reinforcement learning's loop: each step, walk the environment with the policy as it is now (a collector), keep
    the walks for one update (on-policy) or in a replay buffer of at most buffer transitions (off-policy), then a
    gradient step on objective(policy, batch). Not train: its data is made by the model being trained, and lives as
    long as the collector or the buffer keeps it, not as long as a fixed dataset."""
    ...


@cmd(CodecCmd, "Codec fitting (BPE merges, a vocabulary)")
def fit_codec(codec: Codec[Any, Any], data: Dataset[Any], /) -> None:
    """Fit a codec to a corpus by its own rule, in place: BPE merges the most frequent pairs until the vocabulary is
    full, a unigram model prunes. (A learned codec, VQ-VAE or EnCodec, is a model: train.)"""
    ...


@cmd(TrainCmd, "Least squares (closed form, ridge)", side="model")
def least_squares(model: nn.Module, data: Dataset[Any], /, *, ridge: float = 0.0) -> None:
    """Solve for a linear layer's weights in closed form, in place: (XᵀX + λI)⁻¹Xᵀy, XᵀX and Xᵀy accumulated over
    the dataset's batches; ridge regression when ridge is above 0."""
    ...


@cmd(TrainCmd, "Fitting an estimator (fit, partial_fit)")
def fit_estimator(model: SkModel[Any], data: Dataset[Any], /, *, incremental: bool | None = None) -> None:
    """Fit an estimator's model to a dataset, in place: batch by batch by partial_fit when incremental (by default,
    whenever the estimator has it), otherwise every batch gathered and fit once. Each batch is (features, target), or
    features alone for an unsupervised one."""
    ...


@cmd(TrainCmd, "Training step (clipping, mixed precision)", function="train")
def training_step(model: nn.Module, /, *, max_grad_norm: float | None = 1.0, precision: torch.dtype | None = None) -> None:
    """train's settings: autocast the objective, clip the gradient norm."""
    ...


@cmd(TrainCmd, "Two-player games (alternating fits)", function="repeat, train")
def two_player_games(*players: nn.Module) -> None:
    """No single quantity goes down: each player's train on its own loss, in turn, inside a repeat (GANs,
    adversarial training)."""
    ...


# ═══ Weights set directly: NetworkCmd, TrainCmd (an average) ══════════════════════════════════════


@cmd(NetworkCmd, "Pretrain → finetune (transfer)")
def transfer(target: Weights, source: Weights, /) -> None:
    """Start a model from a trained one: copy into the target the source's weights whose names and shapes match (the
    body), keep the target's head."""
    ...


@cmd(NetworkCmd, "Initialization")
def init(model: Weights, /) -> None:
    """Fan-in normal for matrices, zeros for output projections: each residual block starts as the identity."""
    ...


@cmd(TrainCmd, "EMA of weights")
def ema(average: Weights, model: Weights, /, *, decay: float = 0.999) -> None:
    """average ← decay·average + (1 − decay)·model, in place: after each round or step, a smoother copy, and the slow
    target of self-distillation and DQN."""
    ...


# ═══ DeployCmd: Model!, node by node ══════════════════════════════════════════════════════════════


@cmd(DeployCmd, "Freezing", side="agnostic")
def freeze(model: nn.Module, trainable: Callable[[str], bool], /) -> None:
    """Train only the parameters whose name passes a test."""
    ...


@cmd(DeployCmd, "LoRA")
def lora(model: nn.Module, /, *, rank: int = 8) -> None:
    """W + B·A on chosen linear layers, the base frozen: the finetuning update, kept low-rank."""
    ...


@cmd(DeployCmd, "Adapters")
def adapter(model: nn.Module, /, *, bottleneck: int = 8) -> None:
    """After chosen frozen layers, a small bottleneck MLP that trains alone, starting at zero."""
    ...


@cmd(DeployCmd, "Prompt tuning")
def prompt_tuning(model: nn.Module, /, *, n: int) -> None:
    """Learned vectors in front of a frozen model's input; only they train."""
    ...


@cmd(DeployCmd, "Quantization (int8 / int4)")
def quantize(model: Weights, /, *, bits: int = 8) -> None:
    """Weights rounded to 2^(bits−1) − 1 levels a side per row: computing as the low-precision model would."""
    ...


@cmd(DeployCmd, "Low precision: inference", function="quantize")
def low_precision_inference(model: Weights, /, *, bits: int = 8) -> None:
    """int8 / int4 weights."""
    ...


@cmd(DeployCmd, "Parallelism", side="agnostic", function="torch.distributed")
def shard(model: nn.Module, /) -> None:
    """Data, sharded, tensor, pipeline, expert, sequence: fully_shard shards a module in place; DTensor places its
    weights."""
    ...


# ═══ IndexCmd: Index! / Buffer! ═══════════════════════════════════════════════════════════════════


@cmd(IndexCmd, "Index training (IVF centroids, PQ codebooks)")
def train_index(index: Index, sample: Value, /) -> None:
    """Learn the index's structure from a sample of the vectors, in place: k-means centroids for IVF, codebooks for
    PQ (flat and HNSW have nothing to learn). CREATE INDEX, before any rows."""
    ...


@cmd(IndexCmd, "Index insertion")
def insert(index: Index, data: Dataset[Set], /) -> None:
    """Add every batch of the dataset to the index, in place (FAISS add, INSERT). An index over an expression's output
    (embed(x)) goes stale when that expression's model is trained again: build it again."""
    ...


@cmd(IndexCmd, "Index deletion")
def delete(index: Index, ids: Tensor, /) -> None:
    """Remove elements from the index by id, in place (FAISS remove_ids, DELETE)."""
    ...


@cmd(IndexCmd, "Continual learning (replay)")
def extend[C: Container](buffer: Buffer[C], batch: C, /) -> None:
    """Add a batch to a bounded buffer, in place, dropping the oldest (or the lowest priority): past experience to train
    on again (continual learning, off-policy RL, prioritized replay)."""
    ...


# ═══ Where batches come from: CodecCmd, WalkOp (a live policy), OpCmd (a map) ═════════════════════


@cmd(CodecCmd, "Minibatches")
def batches(*data: Container, size: int, shuffle: bool = True) -> Indexed[Any]:
    """Containers in memory as a dataset: random minibatches of size examples, the containers sliced together (a
    tuple per batch when there are several). Indexed, so it can be curated and split."""
    ...


@dataclass(frozen=True)
class Collector(WalkOp[Environment, Dataset[Path], [Predictor]]):
    """Walks of the environment with the policy as it is when each batch is drawn: on-policy data, read inside the
    fit that changes the policy (torchrl's collectors)."""
    title = "Collector (walks of a live policy)"
    steps: int
    batch: int

    def __call__(self, env: Environment, policy: Predictor, /) -> Dataset[Path]: ...


@cmd(CodecCmd, "Data mixture weights")
def mix(*datasets: Indexed[Any], weights: list[float]) -> Indexed[Any]:
    """Several datasets as one (web, code, books), each example weighted so that batches draw from them in proportion
    to the weights: the mixture as one Indexed, to curate and split like any."""
    ...


@cmd(OpCmd, "An expression on each batch")
def map_batches(data: Dataset[Any], f: Callable[..., Any], /) -> Dataset[Any]:
    """f applied to every batch, once per batch as the dataset batches it (never re-batched, since f may depend on
    what a batch holds): how a command reads an expression's output, embeddings to index, features to probe."""
    ...


# ═══ CurateCmd: a Subset ══════════════════════════════════════════════════════════════════════════


@cmd(CurateCmd, "Data deduplication")
def dedup[C](data: Indexed[C], /) -> Subset[C]:
    """Drop exact copies across the whole dataset (by hash): the first of each kept."""
    ...


@cmd(CurateCmd, "Near-duplicate removal (MinHash / LSH)")
def near_dedup[C](data: Indexed[C], /, *, threshold: float = 0.8) -> Subset[C]:
    """Drop examples whose MinHash signatures collide with an earlier one's above a similarity threshold: dedup beyond
    exact copies."""
    ...


@cmd(CurateCmd, "Data filtering by fraction")
def keep_best[C](data: Indexed[C], score: Callable[[Any], Value], /, *, keep: float = 0.5) -> Subset[C]:
    """The best-scoring fraction of the whole dataset: every score first, then the ones above their quantile."""
    ...


@cmd(CurateCmd, "Curriculum learning")
def curriculum[C](data: Indexed[C], difficulty: Callable[[Any], Value], /) -> Subset[C]:
    """The dataset sorted by difficulty, easy first: a global sort, so it reads every batch before the first comes out."""
    ...


@cmd(CurateCmd, "Random subsampling")
def subsample[C](data: Indexed[C], /, *, fraction: float, seed: int = 0) -> Subset[C]:
    """A random fraction of the examples, without replacement: a smaller run, a quick look."""
    ...


@cmd(CurateCmd, "Resampling (importance sampling, bootstrap)")
def resample[C](data: Indexed[C], weight: Callable[[Any], Value], /, *, n: int | None = None, seed: int = 0) -> Subset[C]:
    """n examples drawn with replacement, each in proportion to its weight: importance sampling, or the bootstrap when
    every weight is 1 (n defaults to the dataset's size)."""
    ...


@cmd(CurateCmd, "Class rebalancing (over- and undersampling)")
def rebalance[C](data: Indexed[C], label: Callable[[Any], Tensor], /, *, mode: str = "oversample", seed: int = 0) -> Subset[C]:
    """As many examples of each class as of the largest ("oversample", repeating the rarer ones) or the smallest
    ("undersample", dropping some of the commoner ones)."""
    ...


# ═══ PartitionCmd: splits of Subsets ══════════════════════════════════════════════════════════════


@cmd(PartitionCmd, "Train / validation / test split")
def train_test_split[C](data: Indexed[C], /, *, fractions: tuple[float, ...] = (0.8, 0.1, 0.1),
                        label: Callable[[Any], Tensor] | None = None, seed: int = 0) -> tuple[tuple[Subset[C], ...], ...]:
    """One split, at random, into parts of the given fractions (train, validation, test), each class in the same
    proportions in every part when label says what an example's class is (stratified)."""
    ...


@cmd(PartitionCmd, "Splits from a splitter")
def folds[C](data: Indexed[C], /, *, splitter: Splitter, label: Callable[[Any], Tensor] | None = None,
             groups: Callable[[Any], Tensor] | None = None) -> tuple[tuple[Subset[C], ...], ...]:
    """The splits of any scikit-learn splitter, each a (train, test) pair: label gives it the classes to stratify by,
    groups the groups to keep together (each called on batches, one value per example)."""
    ...


@cmd(PartitionCmd, "k-fold cross-validation", function="sklearn.model_selection.KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit")
def k_fold[C](data: Indexed[C], /, *, splitter: Splitter, label: Callable[[Any], Tensor] | None = None,
              groups: Callable[[Any], Tensor] | None = None) -> tuple[tuple[Subset[C], ...], ...]:
    """k (train, test) splits, each example tested once: plain, stratified by class, by group, or forward in time."""
    return folds(data, splitter=splitter, label=label, groups=groups)


# ═══ OpCmd: Dataset → a ═══════════════════════════════════════════════════════════════════════════


@cmd(OpCmd, "Evaluation (a metric over a dataset)")
def evaluate(data: Dataset[Any], metric: Callable[..., Tensor], model: nn.Module | None = None, /) -> Tensor:
    """A per-batch metric (accuracy, a loss, perplexity), averaged over every batch, weighted by their sizes; given a
    model, the metric is called as metric(model, *batch), as a loss is."""
    ...


@cmd(OpCmd, "Whole-dataset metric")
def metric(data: Dataset[tuple[Tensor, Tensor]], /, *, fn: Callable[[Any, Any], Any]) -> Any:
    """A metric of every prediction and target at once, not a mean of per-batch values: data is (prediction, target)
    pairs, gathered, then fn(targets, predictions), as scikit-learn's metrics take them."""
    ...


@cmd(OpCmd, "Classification metrics (AUC, F1, precision / recall, confusion matrix)",
     function="sklearn.metrics.roc_auc_score, f1_score, precision_recall_fscore_support, confusion_matrix")
def classification_metrics(data: Dataset[tuple[Tensor, Tensor]], /, *, fn: Callable[[Any, Any], Any]) -> Any:
    """The ones that need every score ranked or counted together: ROC AUC, F1, precision and recall, a confusion matrix."""
    return metric(data, fn=fn)


@cmd(OpCmd, "Streaming metric")
def streaming(data: Dataset[tuple[Tensor, Tensor]], /, *, metric: StreamMetric) -> Tensor:
    """The same number as metric without keeping every prediction: the metric is reset, updated on each (prediction,
    target) batch, then computed (torchmetrics' API)."""
    ...


@cmd(OpCmd, "Calibration error, FID (streaming)",
     function="torchmetrics.classification.CalibrationError, torchmetrics.image.fid.FrechetInceptionDistance")
def streaming_metrics(data: Dataset[tuple[Tensor, Tensor]], /, *, metric: StreamMetric) -> Tensor:
    """Metrics of a whole dataset that keep running totals instead of every prediction: calibration error, FID."""
    return streaming(data, metric=metric)


@cmd(OpCmd, "Fit and predict (transductive)")
def fit_predict(data: Dataset[Any], /, *, estimator: Estimator) -> Tensor:
    """A fresh clone of the estimator fitted to the whole dataset, and what it says of each example: for methods that
    cannot label new data, only the data they were fitted to (fit_predict)."""
    ...


@cmd(OpCmd, "Density clustering (DBSCAN, HDBSCAN)", function="sklearn.cluster.DBSCAN, HDBSCAN, OPTICS")
def dbscan(data: Dataset[Any], /, *, estimator: Estimator) -> Tensor:
    """Clusters as dense regions, how many found rather than given, some examples left as noise."""
    return fit_predict(data, estimator=estimator)


@cmd(OpCmd, "Hierarchical and spectral clustering", function="sklearn.cluster.AgglomerativeClustering, SpectralClustering")
def hierarchical_clustering(data: Dataset[Any], /, *, estimator: Estimator) -> Tensor:
    """Clusters merged bottom up, the closest pair first, or cut from a graph of similarities (spectral)."""
    return fit_predict(data, estimator=estimator)


@cmd(OpCmd, "Fit and transform (transductive)")
def fit_transform(data: Dataset[Any], /, *, estimator: Estimator) -> Tensor:
    """A fresh clone of the estimator fitted to the whole dataset, and each example's new features: for embeddings that
    place only the data they were fitted to (fit_transform)."""
    ...


@cmd(OpCmd, "Neighbour embeddings (t-SNE, UMAP)", function="sklearn.manifold.TSNE, umap.UMAP")
def embedding_2d(data: Dataset[Any], /, *, estimator: Estimator) -> Tensor:
    """A low-dimensional map that keeps each example's neighbours near it: for looking at data, not for features."""
    return fit_transform(data, estimator=estimator)


@cmd(OpCmd, "Accumulate (a scan across batches)")
def accumulate(data: Dataset[Any], s: Scan[Any, Any, Any], /) -> Any:
    """A Scan's state carried across a dataset's batches, its final state returned: normalization statistics, a
    histogram, any metric that is not a mean."""
    ...


# ═══ Phenomena: observed, not computed ════════════════════════════════════════════════════════════

phenomenon("Implicit regularization of SGD", "a property of training dynamics, seen in eval curves")
phenomenon("Double descent / benign overfitting", "seen by sweeping model or data size")
phenomenon("Grokking", "delayed generalization in long runs")
phenomenon("Superposition", "more features than dimensions; measured with sparse autoencoders")
phenomenon("General methods + scale beat hand-engineering", "an empirical lesson (the bitter lesson), not an op")

# ═══ Meta-primitives: each is a property of some groups ═══════════════════════════════════════════

meta("Bake in symmetry by sharing weights", (ConvertOp, LayerOp), "the same weights wherever the container relates elements: conv on a grid, attention on a set, messages on a graph")
meta("Let the input decide the computation", (ConvertOp, ElementwiseOp), "attention weights, scan coefficients and expert choices computed from the data")
meta("Predict the hidden part from the visible part", (ElementwiseOp,), "every self-supervised signal is a split into Holes; generation fills them back")
meta("Turn one hard step into many easy ones", (ElementwiseOp, WalkOp, ExtendOp), "a token, a denoising step, an update at a time: a state, stepped")
meta("Learning is compression", (ElementwiseOp,), "bottlenecks, codebooks and students: the target, from a smaller description")
meta("Bootstrap from yourself", (TrainCmd,), "targets made by your own (older) model: TD, self-distillation, self-play, AlphaZero")
meta("Amortize, or search", (ElementwiseOp, WalkOp, ExtendOp, SearchOp), "one forward pass that answers at once, or a tree grown by search")
meta("Every loss is a likelihood", (ScoreOp,), "Loss()(pred, target): what the target holds picks which")
meta("Not every objective is a loss", (ReduceOp, ScoreOp), "a return is a reduce of a path; its gradient comes from scoring the path, or there is none")
meta("Structure decides the computation", (ConvertOp, LayerOp), "the container picks what each element reads")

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
    /). A group's own *rest: R.args, **named: R.kwargs is written *R: whatever else its methods take."""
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


def _signature_text(name: str, fn: Callable[..., Any], skip: int = 1) -> str:
    """name(params) -> returns, for __call__ just (params) -> returns, its type parameters shown when it has some."""
    tparams = getattr(fn, "__type_params__", ())
    generic = f"[{', '.join(_type_parameter(t) for t in tparams)}]" if tparams else ""
    ret = inspect.signature(fn).return_annotation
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
    """A class header as written in this file: BestOfN(ReduceOp[Path, Path, [Value]]), ReduceOp[C, A, **R = []]."""
    if "group" in cls.__dict__:
        params = getattr(cls, "__type_params__", ())
        return cls.__name__ + (f"[{', '.join(map(_type_parameter, params))}]" if params else "")
    source = inspect.getsource(cls)
    return source[source.index("class ") + 6 : source.index(":\n")]


def _settings_text(cls: type) -> str:
    """Its settings, as written: n: int, kind: str = "bpe"."""
    out = []
    for f in fields(cls) if is_dataclass(cls) else ():
        default = (_value(f.default) if f.default is not MISSING else
                   _value(f.default_factory()) if f.default_factory is not MISSING else None)
        out.append(f"{f.name}: {f.type}" + (f" = {default}" if default is not None else ""))
    return ", ".join(out)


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
                            print(f"  {yellow(_signature_text(name, fn))}")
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
                            print(f"    {yellow(_signature_text(mname, fn))}")
                        if is_dataclass(cls) and fields(cls):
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
