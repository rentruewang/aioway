# Copyright (c) AIoWay Authors - All Rights Reserved

"End to end: fit a small model on MNIST, with a checkpoint per epoch."

import pytest
from torch import nn, optim

from aioway.cmds import Accuracy, ColStatMetric, Eval, FitIter, Train
from aioway.contrib.mnist import MnistDataset
from aioway.io import WeightStore


@pytest.fixture(scope="module")
def mnist() -> MnistDataset:
    return MnistDataset()


def test_fit_mnist(mnist: MnistDataset, tmp_path):
    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    metric = ColStatMetric({"acc": Accuracy(10, average="micro")})
    store = WeightStore(tmp_path)

    epochs = FitIter(
        model,
        optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        mnist,
        mnist,
        metric,
        train=Train(batch_size=256),
        eval=Eval(batch_size=1024),
        epochs=1,
        store=store,
    )
    list(epochs)

    # Way above chance (0.1).
    assert metric.compute()["acc"] > 0.5
    assert len(store) == 1
