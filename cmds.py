"""
cmds.py: the catalog's commands (ops are in ops.py). A command (a statement) is a function, marked @cmd with its
group: an imperative function, run when called, its data positional, its settings keyword-only:

    @cmd(TrainCmd, "Training")                          # a statement: it changes a module (!)
    def train(model: nn.Module, objective: Callable[..., Tensor], data: Dataset[Any], /, *, steps: int) -> None: ...

    train(net, loss, corpus, steps=200)     # a line of its own, run now: net changes in place, nothing is returned

Commands are not lazy: a command that stands for several does its dispatching in its own body, so nothing rewrites
it. @cmd returns the function as it is: for now an identity, later where commands are served as MCP tools (name,
docstring and type hints are all a tool needs). Commands take datasets, or change something in place: writes, and
the blocking work that needs every batch.

A group is a class, for the catalog; its __call__ is the form its functions take.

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
  MiscCmd                       (*args) -> Any                   not placed yet: an empty replay buffer

A command is never a value inside an expression: in a script (program.py) it is a line of its own, as a SQL write
or CREATE INDEX sits at the top of a statement. One that returns None changes its first argument (!) in place;
dataset commands change nothing but read every batch. What a command changes is never a config: calling a create
command makes the new thing (tokenizer(vocab=32_000)), which commands then change and expressions read.

Supervised learning is train on (input, target) batches with the Loss its target picks: classes make it
classification, real values regression, for any model that predicts the target (Network, a linear layer, KNN, a
boosted-trees estimator). Classical methods are scikit-learn's, whose API comes in a few kinds, each one of ours:
an estimator is made (sklearn) and fitted (fit_estimator), its predict and transform are expressions, fit_predict and
fit_transform read a whole dataset, a splitter partitions one (folds), a metric reduces one (metric).

Curating, splitting and sampling all choose examples, so they all return a Subset: a sub-dataset that batches like
any other and remembers what chose it, so a run can log which examples each step saw.

The use cases at the end (classify, gpt, finetune, …) are the high-level commands MCP will serve: @cmd() with no
group, so not listed in the catalog. Phenomena are observed rather than computed; the meta-primitives are properties
of the groups; the well-known works are programs of methods (program.py).

    python cmds.py                prints the whole catalog, ops and commands
    python cmds.py --explain      with what each one does
    python cmds.py --short        one line per method
"""

from __future__ import annotations

import copy
import inspect
import re
from collections.abc import Callable
from typing import Any

import torch
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

from data import (
    Buffer, Codec, Container, Dataset, Environment, Estimator, Example, Grid, Index, Indexed, Model, Path, Predictor, Scan, Seq, Set, SkModel, Splitter, StreamMetric, Subset, Temporal, Value, Weights,
)
from ops import (
    Accuracy, AllAtOnce, Beam, Blank, CFG, CFGDropout, ColorJitter, Condition, ConvertOp, DPO, DiscountedReturn, ENTRIES, ElementwiseOp, Encoder, Entry, EnvTree, ExtendOp, Fill, Flatten, Given, Greedy, InfoNCE, KNN, KVCache, LMTree, Layer, LayerOp, Loss, MPC, Mask, MeanBaseline, Method, MostConfident, Network, NextToken, Noise, Objective, Observe, Optimizer, Patchify, RandomCrop, RandomFlip, Reconstruction, ReduceOp, Reinforce, SAE, SFT, Sample, ScoreOp, SearchOp, Temperature, TopP, Transitions, Walk, WalkOp, WarmupCosine, WorldModel, _BY_FN, _short, meta, phenomenon, print_catalog, short,
)

# ═══ Commands: functions ═════════════════════════════════════════════════════════════════════════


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


class MiscCmd(Stmt):
    """A command not placed in a group yet."""
    group, family, form, side = "misc", "misc", "not placed yet", "agnostic"

    def __call__(self, *args: Any, **named: Any) -> Any: ...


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
meta("Every loss is a likelihood", (ScoreOp,), "Loss(pred, target)(): what the target holds picks which")
meta("Not every objective is a loss", (ReduceOp, ScoreOp), "a return is a reduce of a path; its gradient comes from scoring the path, or there is none")
meta("Structure decides the computation", (ConvertOp, LayerOp), "the container picks what each element reads")

# ═══ Examples: high-level commands (not listed) ══════════════════════════════════════════════════


# ═══ Commands that build a model, train it, and return it ═══════════════════════════════════════


@cmd()
def classify(x: Container, labels: Value, /, *, steps: int = 1000, batch: int = 64) -> Predictor:
    """Any container → a label: the types pick the layers, the label picks the loss. A statement (it trains), though
    it changes nothing it is given: the model is new."""
    model = Network(x, target=labels)
    train(model, Objective(), batches(x, labels, size=batch), steps=steps)
    return model


@cmd()
def generate(data: Container, /, *, steps: int = 1000, fill_steps: int = 16, n: int = 8, split: ElementwiseOp[Container, Example] | None = None) -> Container:
    """Learn any container by hiding parts of it, then generate n by filling the holes back in. split says how
    (Noise by default; Mask, NextToken), a step function; AllAtOnce fills every hole at once."""
    split = split or Noise()
    ex = split(data)
    model = Network(ex.input, target=ex.target)
    train(model, Objective(split=split), batches(data, size=64), steps=steps)
    return Fill(Blank(data[: n]), model, order=AllAtOnce(), steps=fill_steps)()


@cmd()
def language_model(corpus: Dataset[Temporal], prompt: Temporal, /, *, steps: int = 1000, beam: int = 4, length: int = 32) -> Path:
    """Next-token prediction over a dataset, then generation as walking the LM's tree with a beam."""
    ex = NextToken(corpus.__domain__)()
    lm = Network(ex.input, target=ex.target)
    train(lm, Objective(split=NextToken()), corpus, steps=steps)
    return Walk(LMTree(lm, prompt), choose=Beam(k=beam), steps=length)()


@cmd()
def plan(env: Environment, experience: Path, /, *, steps: int = 1000, horizon: int = 50) -> Path:
    """Learn what follows each action from experience, then act by planning inside that model."""
    batch = Transitions(experience)()
    before = Condition(Value(batch.data["state"]), Value(batch.data["action"]))()
    after = Value(batch.data["next_state"])
    world = Network(before, target=after)
    train(world, Objective(), batches(before, after, size=64), steps=steps)
    tree = EnvTree(env)()
    return Walk(MPC(tree, WorldModel(tree, world)), choose=Greedy(), steps=horizon)()


@cmd()
def search_documents(embed: Predictor, documents: Set, queries: Value, /, *, kind: str = "ivf", k: int = 10) -> Set:
    """CREATE INDEX, then look up: training and filling the index are statements, searching it an expression."""
    vectors = Value(embed(documents))
    memory = new_index(vectors, kind=kind)
    train_index(memory, vectors)
    insert(memory, batches(vectors, size=1024, shuffle=False))
    return memory.search(queries, k)[0]


@cmd()
def curation(*sources: Indexed[Temporal], quality: Callable[[Temporal], Value], weights: list[float], keep: float = 0.5) -> Subset[Temporal]:
    """Mix the sources, drop the copies, keep the better fraction, easy first: each step reads every batch. What comes
    out is a Subset of the mixture, and its repr says which steps chose it."""
    data = near_dedup(dedup(mix(*sources, weights=weights)))
    return curriculum(keep_best(data, quality, keep=keep), quality)


# ═══ Updates: they change the model they are given, and return None ═══════════════════════════════


@cmd()
def reinforcement_learning(policy: Predictor, env: Environment, /, *, rounds: int = 100, steps: int = 10, horizon: int = 50, gamma: float = 0.99) -> None:
    """Rounds of walking the environment's tree with the policy and learning from the paths (REINFORCE with a
    batch-mean baseline). The policy changes in place."""
    def objective(policy: Predictor, path: Path) -> Tensor:
        return Reinforce(path, MeanBaseline(DiscountedReturn(path, gamma=gamma)))()

    train_rl(policy, env, objective, steps=rounds * steps, horizon=horizon)


@cmd()
def align(policy: Predictor, chosen: Temporal, rejected: Temporal, /, *, steps: int = 500, beta: float = 0.1, batch: int = 8) -> None:
    """Preferences, without a reward model: DPO against a frozen copy of the policy as it was. The policy changes in
    place."""
    reference = frozen_copy(policy)
    train(policy, DPO(reference=reference, beta=beta), batches(chosen, rejected, size=batch), steps=steps)


@cmd()
def finetune(base: nn.Module, data: Dataset[Temporal], /, *, rank: int = 8, steps: int = 500) -> None:
    """A pretrained model, frozen, with a low-rank update trained on new data. The model changes in place: LoRA adds
    the update, Train fits it."""
    lora(base, rank=rank)
    train(base, Objective(split=NextToken()), data, steps=steps)


# ═══ Commands that fit a new model to what a model computes ════════════════════════════════════


@cmd()
def probe(model: Predictor, layer: nn.Module, x: Container, labels: Value, /, *, features: int = 1024, steps: int = 1000) -> dict[str, Any]:
    """Is a feature readable along one direction? Fit a linear probe to a layer's activations (closed form), and a
    sparse autoencoder to decompose them. A statement: both are fitted, though the model is only read."""
    acts = Value(Observe(model, layer)()(x))
    probe = Layer(acts, module=nn.LazyLinear(1))
    least_squares(probe, batches(acts, labels, size=1024))
    sae = SAE(acts, d=acts.data.shape[-1], features=features)
    train(sae, Objective(split=Reconstruction()), batches(acts, size=256), steps=steps)
    return {"probe": probe, "features": sae}


# ═══ Classical machine learning: scikit-learn's estimators, made, fitted, then called ═════════════


@cmd()
def tabular(x: Value, y: Value, test_x: Value, test_y: Value, /, *, n_trees: int = 200, k: int = 5) -> dict[str, Tensor]:
    """Feature vectors and a target: features standardized by the training data only, then gradient-boosted trees,
    logistic (or linear) regression and k nearest neighbours, each scored on held-out data. The target's type picks
    classification or regression for the last two; the estimator says which for the trees."""
    scaler = standardize(estimator=StandardScaler())
    fit_estimator(scaler, batches(x, size=1024))
    x, test_x = scaler.transform(x), scaler.transform(test_x)
    data = batches(x, y, size=1024)
    boosted = trees(estimator=HistGradientBoostingClassifier(max_iter=n_trees))
    fit_estimator(boosted, data)
    linear = Layer(x, module=nn.LazyLinear(int(y.data.max()) + 1))
    train(linear, Objective(), data, steps=500)
    memory = new_index(x)
    insert(memory, batches(x, size=1024, shuffle=False))
    return {"boosted trees": Accuracy(boosted.predict(test_x).data, test_y)(), "linear": Accuracy(Layer(test_x, module=linear.module), test_y)(),
            "kNN": Accuracy(KNN(memory, test_x, y, k=k), test_y)()}


@cmd()
def cluster(x: Value, /, *, dim: int = 16, k: int = 10) -> dict[str, Tensor]:
    """No labels: project onto the principal components, find k clusters there, and the dense regions without a k
    (DBSCAN, which labels only the data it is fitted to: a dataset statement)."""
    projection = pca(estimator=PCA(n_components=dim))
    fit_estimator(projection, batches(x, size=1024))
    z = projection.transform(x)
    clusters = kmeans(estimator=KMeans(n_clusters=k))
    fit_estimator(clusters, batches(z, size=1024))
    return {"k-means": clusters.predict(z).data, "density": dbscan(batches(z, size=1024, shuffle=False), estimator=DBSCAN(eps=0.5))}


@cmd()
def cross_validate(x: Container, labels: Value, /, *, k: int = 5, steps: int = 500) -> dict[str, Any]:
    """k folds, each class in the same proportion in each: a new network trained on each fold's train part and scored
    on its test part. Each part is a Subset, so the run can log which examples each fold trained on."""
    loss = Objective()
    folds = k_fold(batches(x, labels, size=64), splitter=StratifiedKFold(n_splits=k, shuffle=True), label=lambda batch: batch[1].data)
    scores: list[Tensor] = []
    for part, test in folds:
        model = Network(x, target=labels)
        train(model, loss, part, steps=steps)
        scores.append(evaluate(test, loss, model))
    return {"mean": torch.stack(scores).mean(), "folds": scores}


# ═══ More well-known algorithms ═══════════════════════════════════════════════════════════════════


@cmd()
def gpt(texts: Dataset[list[str]], prompt: list[str], /, *, vocab: int = 32_000, steps: int = 1000, length: int = 64) -> list[str]:
    """GPT end to end: a tokenizer fitted to the raw text, a causal Transformer trained on next-token prediction with
    warmup and cosine decay, then nucleus sampling at a temperature, with a KV cache."""
    codec = tokenizer(vocab=vocab)
    fit_codec(codec, texts)
    corpus: Dataset[Temporal] = map_batches(texts, codec.encode)
    ex = NextToken(corpus.__domain__)()
    lm = Network(ex.input, target=ex.target, d=256, depth=6)
    schedule = WarmupCosine(warmup=steps // 10, total=steps)
    train(lm, Objective(split=NextToken()), corpus, steps=steps, schedule=schedule)
    tree = KVCache(TopP(Temperature(LMTree(lm, codec.encode(prompt)), t=0.8), p=0.9))()
    return codec.decode(Walk(tree, choose=Sample(), steps=length)().end)


@cmd()
def bert(corpus: Dataset[Temporal], texts: Temporal, labels: Value, /, *, ratio: float = 0.15, steps: int = 1000) -> Predictor:
    """BERT: pretrain an encoder by predicting 15% masked tokens, then fine-tune a classifier that starts from its
    weights (Transfer copies the body, keeps the new head)."""
    ex = Mask(corpus.__domain__, ratio=ratio)()
    encoder = Network(ex.input, target=ex.target, d=256, depth=6)
    train(encoder, Objective(split=Mask(ratio=ratio)), corpus, steps=steps)
    classifier = Network(texts, target=labels, d=256, depth=6)
    transfer(classifier, encoder)
    train(classifier, Objective(), batches(texts, labels, size=32), steps=steps // 10)
    return classifier


@cmd()
def instruction_tuning(base: Predictor, chats: Dataset[Temporal], /, *, prompt_len: int, rank: int = 8, steps: int = 300) -> None:
    """Instruction tuning with LoRA: a low-rank update on a frozen base, the loss on the response only (the prompt is
    read, never predicted). The model changes in place."""
    lora(base, rank=rank)
    train(base, Objective(split=SFT(prompt_len=prompt_len)), chats, steps=steps)


@cmd()
def distill(teacher: Predictor, x: Container, y: Container, /, *, steps: int = 500) -> Predictor:
    """Knowledge distillation: a small student trained toward a large teacher's softened predictions."""
    student = Network(x, target=y, d=64, depth=2)

    def objective(model: Predictor, batch: Container) -> Tensor:
        return Loss(model(batch), Value(teacher(batch)))()

    train(student, objective, batches(x, size=64), steps=steps)
    return student


@cmd()
def mae(images: Grid, /, *, patch: int = 16, ratio: float = 0.75, steps: int = 1000) -> Predictor:
    """Masked autoencoder: an image as a sequence of patches, 75% of them hidden and predicted from the rest."""
    patches = Flatten(Patchify(images, size=patch))()
    ex = Mask(patches, ratio=ratio)()
    model = Network(ex.input, target=ex.target, d=256, depth=8)
    train(model, Objective(split=Mask(ratio=ratio)), batches(patches, size=256), steps=steps)
    return model


def augment(x: Any) -> Any:
    """A random crop, flip and colour jitter: called twice, two views of the same images."""
    return ColorJitter(RandomFlip(RandomCrop(x, padding=4)), strength=0.4)()


@cmd()
def simclr(images: Grid, /, *, dim: int = 128, steps: int = 1000) -> Model[Container, Value]:
    """SimCLR: two augmented views of each image, embedded so that each finds its partner among the batch."""
    encoder = Encoder(images, dim=dim)

    def objective(model: Model[Container, Value], x: Grid) -> Tensor:
        return InfoNCE(model(augment(x)), model(augment(x)))()

    train(encoder, objective, batches(images, size=256), steps=steps)
    return encoder


@cmd()
def flow_matching(images: Grid, labels: Value, /, *, w: float = 3.0, steps: int = 1000, fill_steps: int = 50) -> Grid:
    """Class-conditional flow matching with classifier-free guidance: learn the velocity from noise to data with the
    label dropped 10% of the time, then integrate the guided velocity from pure noise."""
    ex = Noise(images)()
    velocity = Network(ex.input, target=ex.target, d=256, depth=8)

    def objective(model: Predictor, x: Grid, y: Value) -> Tensor:
        noised = Noise(x)()
        return Loss(model(Condition(noised.input.known, y)), noised.target)()

    train(CFGDropout(velocity, p=0.1)(), objective, batches(images, labels, size=128), steps=steps)
    guided = CFG(Given(velocity, labels), Given(velocity, None), w=w)()
    return Fill(Blank(images), guided, order=AllAtOnce(), steps=fill_steps)()


@cmd()
def maskgit(images: Grid, codec: Codec[Grid, Grid], /, *, steps: int = 1000, fill_steps: int = 12) -> Grid:
    """MaskGIT: images as grids of codebook ids (a fitted image tokenizer), trained to fill random masks; generated by
    unmasking the surest ids first, a few more each step."""
    tokens = codec.encode(images)
    ex = Mask(tokens)()
    model = Network(ex.input, target=ex.target, d=256, depth=8)
    train(model, Objective(split=Mask()), batches(tokens, size=128), steps=steps)
    return codec.decode(Fill(Blank(tokens), model, order=MostConfident(), steps=fill_steps)())


if __name__ == "__main__":
    import sys

    print_catalog(explain="--explain" in sys.argv, short="--short" in sys.argv)
