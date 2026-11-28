"""
examples.py: use cases written against the interface (catalog.py). They show how the methods fit together; they run
once the methods are implemented.

The catalog's rule decides what kind each one is. A use case that trains or reads a whole dataset is a command: a
function marked @cmd, its data positional, its settings keyword-only, run when called; one that changes what it is
given returns None, as train does. These are the high-level commands MCP will serve as tools later (@cmd is an
identity for now). One that only reads is an expression (Expr), a config like the catalog's ops: a
@dataclass(frozen=True) whose fields are its settings and whose __call__ takes the data. The examples are not listed in
the catalog: @cmd() is given no group.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn

import catalog as C
from catalog import Expr, cmd
from data import Codec, Container, Dataset, Environment, Example, Grid, Holes, Indexed, Model, Path, Predictor, Set, Subset, Temporal, Value

# ═══ Statements that build a model, train it, and return it ═══════════════════════════════════════


@cmd()
def classify(x: Container, labels: Value, /, *, steps: int = 1000, batch: int = 64) -> Predictor:
    """Any container → a label: the types pick the layers, the label picks the loss. A statement (it trains), though
    it changes nothing it is given: the model is new."""
    model = C.Network(target=labels)
    C.train(model, C.Objective(), C.batches(x, labels, size=batch), steps=steps)
    return model


@cmd()
def generate(data: Container, /, *, steps: int = 1000, fill_steps: int = 16, n: int = 8, split: Callable[[Container], Example] = C.Noise()) -> Container:
    """Learn any container by hiding parts of it, then generate n by filling the holes back in. split says how
    (Noise by default; Mask, NextToken); AllAtOnce fills every hole at once."""
    ex = split(data)
    model = C.Network(target=ex.target)
    C.train(model, C.Objective(split=split), C.batches(data, size=64), steps=steps)
    return C.Fill(steps=fill_steps)(C.Blank()(data[: n]), model, C.AllAtOnce())


@cmd()
def language_model(corpus: Dataset[Temporal], prompt: Temporal, /, *, steps: int = 1000, beam: int = 4, length: int = 32) -> Path:
    """Next-token prediction over a dataset, then generation as walking the LM's tree with a beam."""
    ex = C.NextToken()(corpus.__domain__)
    lm = C.Network(target=ex.target)
    C.train(lm, C.Objective(split=C.NextToken()), corpus, steps=steps)
    return C.Walk(steps=length)(C.LMTree()(lm, prompt), C.Beam(k=beam))


@cmd()
def plan(env: Environment, experience: Path, /, *, steps: int = 1000, horizon: int = 50) -> Path:
    """Learn what follows each action from experience, then act by planning inside that model."""
    batch = C.Transitions()(experience)
    before = C.Condition()(Value(batch.data["state"]), Value(batch.data["action"]))
    after = Value(batch.data["next_state"])
    world = C.Network(target=after)
    C.train(world, C.Objective(), C.batches(before, after, size=64), steps=steps)
    tree = C.EnvTree()(env)
    return C.Walk(steps=horizon)(C.MPC()(tree, C.WorldModel()(tree, world)), C.Greedy())


@cmd()
def search_documents(embed: Predictor, documents: Set, queries: Value, /, *, kind: str = "ivf", k: int = 10) -> Set:
    """CREATE INDEX, then look up: training and filling the index are statements, searching it an expression."""
    vectors = Value(embed(documents))
    memory = C.new_index(vectors, kind=kind)
    C.train_index(memory, vectors)
    C.insert(memory, C.batches(vectors, size=1024, shuffle=False))
    return memory.search(queries, k)[0]


@cmd()
def curation(*sources: Indexed[Temporal], quality: Callable[[Temporal], Value], weights: list[float], keep: float = 0.5) -> Subset[Temporal]:
    """Mix the sources, drop the copies, keep the better fraction, easy first: each step reads every batch. What comes
    out is a Subset of the mixture, and its repr says which steps chose it."""
    data = C.near_dedup(C.dedup(C.mix(*sources, weights=weights)))
    return C.curriculum(C.keep_best(data, quality, keep=keep), quality)


# ═══ Updates: they change the model they are given, and return None ═══════════════════════════════


@cmd()
def reinforcement_learning(policy: Predictor, env: Environment, /, *, rounds: int = 100, steps: int = 10, horizon: int = 50, gamma: float = 0.99) -> None:
    """Rounds of walking the environment's tree with the policy and learning from the paths (REINFORCE with a
    batch-mean baseline). The policy changes in place."""
    def objective(policy: Predictor, path: Path) -> Tensor:
        return C.Reinforce()(path, C.MeanBaseline()(C.DiscountedReturn(gamma=gamma)(path)))

    C.train_rl(policy, env, objective, steps=rounds * steps, horizon=horizon)


@cmd()
def align(policy: Predictor, chosen: Temporal, rejected: Temporal, /, *, steps: int = 500, beta: float = 0.1, batch: int = 8) -> None:
    """Preferences, without a reward model: DPO against a frozen copy of the policy as it was. The policy changes in
    place."""
    reference = C.frozen_copy(policy)
    C.train(policy, C.DPO(reference=reference, beta=beta), C.batches(chosen, rejected, size=batch), steps=steps)


@cmd()
def finetune(base: nn.Module, data: Dataset[Temporal], /, *, rank: int = 8, steps: int = 500) -> None:
    """A pretrained model, frozen, with a low-rank update trained on new data. The model changes in place: LoRA adds
    the update, Train fits it."""
    C.lora(base, rank=rank)
    C.train(base, C.Objective(split=C.NextToken()), data, steps=steps)


# ═══ Expressions: they only read ══════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Inpaint(Expr):
    """Fill only some holes: the known pixels stay at level 0."""

    steps: int = 16

    def __call__(self, model: Predictor, image: Grid, missing: Tensor, /) -> Grid:
        return C.Fill(steps=self.steps)(Holes(image, missing.float()), model, C.AllAtOnce())


@dataclass(frozen=True)
class DecodeWithSearch(Expr):
    """The same tree, walked four ways: one state type (PartialTree), different choosers and reshapes."""

    steps: int = 32

    def __call__(self, lm: Predictor, prompt: Temporal, verify: Callable[[Tensor], Tensor], /) -> dict[str, Any]:
        tree = C.LMTree()(lm, prompt)
        walk = C.Walk(steps=self.steps)
        sampled = walk(C.TopP(p=0.9)(C.Temperature(t=0.8)(tree)), C.Sample())
        n = walk(tree, C.NPaths(n=8, choose=C.Sample()))
        return {"sampled": sampled, "beam": walk(tree, C.Beam(k=4)), "best of 8": C.BestOfN(n=8)(n, Value(verify(n.end))),
                "searched": walk(C.MCTS(simulations=64)(tree), C.Greedy())}


@dataclass(frozen=True)
class Interpret(Expr):
    """Read a layer's activations, steer along a direction, and attribute the output to the input: all reads."""

    alpha: float = 1.0

    def __call__(self, model: Predictor, layer: nn.Module, x: Container, direction: Tensor, /) -> dict[str, Any]:
        return {"activations": C.Observe()(model, layer)(x), "steered": C.Steer(alpha=self.alpha)(model, layer, direction)(x),
                "attribution": C.Attribution()(x, model)}


# ═══ Statements that fit a new model to what a model computes ════════════════════════════════════


@cmd()
def probe(model: Predictor, layer: nn.Module, x: Container, labels: Value, /, *, features: int = 1024, steps: int = 1000) -> dict[str, Any]:
    """Is a feature readable along one direction? Fit a linear probe to a layer's activations (closed form), and a
    sparse autoencoder to decompose them. A statement: both are fitted, though the model is only read."""
    acts = Value(C.Observe()(model, layer)(x))
    probe = C.Layer(nn.LazyLinear(1))
    C.least_squares(probe, C.batches(acts, labels, size=1024))
    sae = C.SAE(d=acts.data.shape[-1], features=features)
    C.train(sae, C.Objective(split=C.Reconstruction()), C.batches(acts, size=256), steps=steps)
    return {"probe": probe, "features": sae}


# ═══ Classical machine learning: scikit-learn's estimators, made, fitted, then called ═════════════


@cmd()
def tabular(x: Value, y: Value, test_x: Value, test_y: Value, /, *, trees: int = 200, k: int = 5) -> dict[str, Tensor]:
    """Feature vectors and a target: features standardized by the training data only, then gradient-boosted trees,
    logistic (or linear) regression and k nearest neighbours, each scored on held-out data. The target's type picks
    classification or regression for the last two; the estimator says which for the trees."""
    scaler = C.standardize(estimator=StandardScaler())
    C.fit_estimator(scaler, C.batches(x, size=1024))
    x, test_x = scaler.transform(x), scaler.transform(test_x)
    data = C.batches(x, y, size=1024)
    boosted = C.trees(estimator=HistGradientBoostingClassifier(max_iter=trees))
    C.fit_estimator(boosted, data)
    linear = C.Layer(nn.LazyLinear(int(y.data.max()) + 1))
    C.train(linear, C.Objective(), data, steps=500)
    memory = C.new_index(x)
    C.insert(memory, C.batches(x, size=1024, shuffle=False))
    return {"boosted trees": C.Accuracy()(boosted.predict(test_x).data, test_y), "linear": C.Accuracy()(linear(test_x), test_y),
            "kNN": C.Accuracy()(C.KNN(k=k)(memory, test_x, y), test_y)}


@cmd()
def cluster(x: Value, /, *, dim: int = 16, k: int = 10) -> dict[str, Tensor]:
    """No labels: project onto the principal components, find k clusters there, and the dense regions without a k
    (DBSCAN, which labels only the data it is fitted to: a dataset statement)."""
    pca = C.pca(estimator=PCA(n_components=dim))
    C.fit_estimator(pca, C.batches(x, size=1024))
    z = pca.transform(x)
    kmeans = C.kmeans(estimator=KMeans(n_clusters=k))
    C.fit_estimator(kmeans, C.batches(z, size=1024))
    return {"k-means": kmeans.predict(z).data, "density": C.dbscan(C.batches(z, size=1024, shuffle=False), estimator=DBSCAN(eps=0.5))}


@cmd()
def cross_validate(x: Container, labels: Value, /, *, k: int = 5, steps: int = 500) -> dict[str, Any]:
    """k folds, each class in the same proportion in each: a new network trained on each fold's train part and scored
    on its test part. Each part is a Subset, so the run can log which examples each fold trained on."""
    loss = C.Objective()
    folds = C.k_fold(C.batches(x, labels, size=64), splitter=StratifiedKFold(n_splits=k, shuffle=True), label=lambda batch: batch[1].data)
    scores: list[Tensor] = []
    for train, test in folds:
        model = C.Network(target=labels)
        C.train(model, loss, train, steps=steps)
        scores.append(C.evaluate(test, loss, model))
    return {"mean": torch.stack(scores).mean(), "folds": scores}


# ═══ More well-known algorithms ═══════════════════════════════════════════════════════════════════


@cmd()
def gpt(texts: Dataset[list[str]], prompt: list[str], /, *, vocab: int = 32_000, steps: int = 1000, length: int = 64) -> list[str]:
    """GPT end to end: a tokenizer fitted to the raw text, a causal Transformer trained on next-token prediction with
    warmup and cosine decay, then nucleus sampling at a temperature, with a KV cache."""
    codec = C.tokenizer(vocab=vocab)
    C.fit_codec(codec, texts)
    corpus: Dataset[Temporal] = C.map_batches(texts, codec.encode)
    ex = C.NextToken()(corpus.__domain__)
    lm = C.Network(target=ex.target, d=256, depth=6)
    schedule = C.WarmupCosine(warmup=steps // 10, total=steps)
    C.train(lm, C.Objective(split=C.NextToken()), corpus, steps=steps, schedule=schedule)
    tree = C.KVCache()(C.TopP(p=0.9)(C.Temperature(t=0.8)(C.LMTree()(lm, codec.encode(prompt)))))
    return codec.decode(C.Walk(steps=length)(tree, C.Sample()).end)


@cmd()
def bert(corpus: Dataset[Temporal], texts: Temporal, labels: Value, /, *, ratio: float = 0.15, steps: int = 1000) -> Predictor:
    """BERT: pretrain an encoder by predicting 15% masked tokens, then fine-tune a classifier that starts from its
    weights (Transfer copies the body, keeps the new head)."""
    ex = C.Mask(ratio=ratio)(corpus.__domain__)
    encoder = C.Network(target=ex.target, d=256, depth=6)
    C.train(encoder, C.Objective(split=C.Mask(ratio=ratio)), corpus, steps=steps)
    classifier = C.Network(target=labels, d=256, depth=6)
    C.transfer(classifier, encoder)
    C.train(classifier, C.Objective(), C.batches(texts, labels, size=32), steps=steps // 10)
    return classifier


@cmd()
def instruction_tuning(base: Predictor, chats: Dataset[Temporal], /, *, prompt_len: int, rank: int = 8, steps: int = 300) -> None:
    """Instruction tuning with LoRA: a low-rank update on a frozen base, the loss on the response only (the prompt is
    read, never predicted). The model changes in place."""
    C.lora(base, rank=rank)
    C.train(base, C.Objective(split=C.SFT(prompt_len=prompt_len)), chats, steps=steps)


@cmd()
def distill(teacher: Predictor, x: Container, y: Container, /, *, steps: int = 500) -> Predictor:
    """Knowledge distillation: a small student trained toward a large teacher's softened predictions."""
    student = C.Network(target=y, d=64, depth=2)

    def objective(model: Predictor, batch: Container) -> Tensor:
        return C.Loss()(model(batch), Value(teacher(batch)))

    C.train(student, objective, C.batches(x, size=64), steps=steps)
    return student


@dataclass(frozen=True)
class SpeculativeDecoding(Expr):
    """Speculative decoding: a small model drafts k tokens, the big one checks them in one pass. The same output as
    the big model's greedy decoding, in fewer of its passes."""

    k: int = 4
    length: int = 64

    def __call__(self, big: Predictor, small: Predictor, prompt: Temporal, /) -> Temporal:
        draft = C.LMTree()(small, prompt)
        return C.Walk(steps=self.length)(C.LMTree()(big, prompt), C.Speculative(draft=draft, k=self.k)).end


@dataclass(frozen=True)
class SelfConsistency(Expr):
    """Self-consistency: n chains of thought per prompt, and the most frequent final answer."""

    n: int = 8
    length: int = 256

    def __call__(self, lm: Predictor, prompts: Temporal, answer: Callable[[Any], Value], /) -> Value:
        paths = C.Walk(steps=self.length)(C.LMTree()(lm, prompts), C.NPaths(n=self.n, choose=C.Sample()))
        return C.MajorityVote(n=self.n)(answer(paths.end))


@cmd()
def mae(images: Grid, /, *, patch: int = 16, ratio: float = 0.75, steps: int = 1000) -> Predictor:
    """Masked autoencoder: an image as a sequence of patches, 75% of them hidden and predicted from the rest."""
    patches = C.Flatten()(C.Patchify(size=patch)(images))
    ex = C.Mask(ratio=ratio)(patches)
    model = C.Network(target=ex.target, d=256, depth=8)
    C.train(model, C.Objective(split=C.Mask(ratio=ratio)), C.batches(patches, size=256), steps=steps)
    return model


def augment(x: Any) -> Any:
    """A random crop, flip and colour jitter: called twice, two views of the same images."""
    return C.ColorJitter(strength=0.4)(C.RandomFlip()(C.RandomCrop(padding=4)(x)))


@cmd()
def simclr(images: Grid, /, *, dim: int = 128, steps: int = 1000) -> Model[Container, Value]:
    """SimCLR: two augmented views of each image, embedded so that each finds its partner among the batch."""
    encoder = C.Encoder(dim=dim)

    def objective(model: Model[Container, Value], x: Grid) -> Tensor:
        return C.InfoNCE()(model(augment(x)), model(augment(x)))

    C.train(encoder, objective, C.batches(images, size=256), steps=steps)
    return encoder


@cmd()
def flow_matching(images: Grid, labels: Value, /, *, w: float = 3.0, steps: int = 1000, fill_steps: int = 50) -> Grid:
    """Class-conditional flow matching with classifier-free guidance: learn the velocity from noise to data with the
    label dropped 10% of the time, then integrate the guided velocity from pure noise."""
    ex = C.Noise()(images)
    velocity = C.Network(target=ex.target, d=256, depth=8)

    def objective(model: Predictor, x: Grid, y: Value) -> Tensor:
        noised = C.Noise()(x)
        return C.Loss()(model(C.Condition()(noised.input.known, y)), noised.target)

    C.train(C.CFGDropout(p=0.1)(velocity), objective, C.batches(images, labels, size=128), steps=steps)
    guided = C.CFG(w=w)(C.Given()(velocity, labels), C.Given()(velocity, None))
    return C.Fill(steps=fill_steps)(C.Blank()(images), guided, C.AllAtOnce())


@cmd()
def maskgit(images: Grid, codec: Codec[Grid, Grid], /, *, steps: int = 1000, fill_steps: int = 12) -> Grid:
    """MaskGIT: images as grids of codebook ids (a fitted image tokenizer), trained to fill random masks; generated by
    unmasking the surest ids first, a few more each step."""
    tokens = codec.encode(images)
    ex = C.Mask()(tokens)
    model = C.Network(target=ex.target, d=256, depth=8)
    C.train(model, C.Objective(split=C.Mask()), C.batches(tokens, size=128), steps=steps)
    return codec.decode(C.Fill(steps=fill_steps)(C.Blank()(tokens), model, C.MostConfident()))
