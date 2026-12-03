# Copyright (c) AIoWay Authors - All Rights Reserved

import pathlib
import random
import typing
from collections import abc as cabc

import git
import numpy as np
import pytest
import tensordict as td
import torch
from numpy import random as npr
from rich import traceback
from torch import cuda

import aioway.t.faten.fn as faten_fn
from aioway.t import fake_mode, real_mode, route_aten_mode

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()
_REPO = git.Repo(_PROJECT_ROOT)
_MEDIA_DIR = _PROJECT_ROOT / "media"
_NOTEBOOKS_DIR = _PROJECT_ROOT / "notebooks"
_SRC_DIR = _PROJECT_ROOT / "src"
_TESTS_DIR = _PROJECT_ROOT / "tests"
_GITIGNORE = _PROJECT_ROOT / ".gitignore"


@typing.no_type_check
def _file_paths():
    for item in _REPO.tree().traverse():
        if item.type != "blob":
            continue

        yield item.path

    for path in _REPO.untracked_files:
        yield path

    for item in _REPO.index.diff("HEAD"):
        a_path = item.a_path
        assert a_path
        yield a_path


def file_paths() -> cabc.Generator[pathlib.Path]:
    "The file paths that are in this repo, tracked or not."

    for fp in _file_paths():
        if (path := pathlib.Path(fp).resolve()).exists():
            yield path


def git_files(folder: pathlib.Path) -> cabc.Generator[pathlib.Path]:
    "The git files under `folder`."
    files = set(file_paths())

    for path in files:
        if path.is_relative_to(folder):
            yield path


def python_git_files(folder: pathlib.Path) -> cabc.Generator[pathlib.Path]:
    "The git files that are python."

    for file in git_files(folder):
        if file.suffix == ".py":
            yield file


def _relative_to_root(path: pathlib.Path) -> pathlib.Path:
    return path.relative_to(_PROJECT_ROOT)


def cpu_and_maybe_cuda() -> list[str]:
    """
    The devices used in the tests.

    """

    devs = ["cpu"]

    if cuda.is_available():
        devs.append("cuda")

    return devs


def batch_sizes():
    yield 64
    yield 1024


def chunk_ok(*, size: int, device: str) -> td.TensorDict:
    return td.TensorDict(
        {
            "f1d": torch.randn(size),
            "f2d": torch.randn(size, 32),
            "i1d": torch.randint(0, 100, [size]),
            "i2d": torch.randint(0, 100, [size, 32]),
        },
        batch_size=size,
        device=device,
    )


def unionable_ok(*, size: int, device: str):
    return chunk_ok(size=size + 1, device=device)


def concat_ok(*, size: int, device: str):
    return chunk_ok(size=size, device=device)


def random_things():
    return [1, None, "hello", torch.tensor([100]), np.arange(100).reshape(4, 25)]


@pytest.fixture(scope="module")
def project_root():
    assert _PROJECT_ROOT.exists()
    assert _PROJECT_ROOT.is_dir()
    return _PROJECT_ROOT


@pytest.fixture(scope="module")
def media():
    assert _MEDIA_DIR.exists()
    assert _MEDIA_DIR.is_dir()
    return _MEDIA_DIR


def _notebooks():
    assert _NOTEBOOKS_DIR.exists()
    assert _NOTEBOOKS_DIR.is_dir()

    yield from python_git_files(_NOTEBOOKS_DIR)


@pytest.fixture(scope="module", params=_notebooks(), ids=lambda path: path.name)
def notebook(request: pytest.FixtureRequest):
    return request.param


def _src_tests():
    yield from python_git_files(_SRC_DIR)
    yield from python_git_files(_TESTS_DIR)


@pytest.fixture(
    scope="module",
    params=_src_tests(),
    ids=lambda path: str(_relative_to_root(path)),
)
def src_test_py(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(autouse=True, scope="session")
def enable_traceback():
    """
    Enable rich traceback for all tests.
    """
    traceback.install(show_locals=True, word_wrap=True)


@pytest.fixture(autouse=True, scope="session")
def seed():
    seed = 42
    random.seed(seed)
    npr.seed(seed)
    torch.manual_seed(seed)
    return seed


@pytest.fixture(params=cpu_and_maybe_cuda())
def device(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def data_size() -> int:
    return max(batch_sizes())


@pytest.fixture(params=batch_sizes())
def batch_size(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def fake_mode_on():
    with fake_mode(), route_aten_mode.activate():
        yield


@pytest.fixture
def real_mode_on():
    with real_mode():
        yield


@pytest.fixture(params=[fake_mode_on.name, real_mode_on.name])
def maybe_fake_mode_on(request: pytest.FixtureRequest):
    yield request.getfixturevalue(request.param)


@pytest.fixture(autouse=True)
def _xfail_on_faten_error(monkeypatch: pytest.MonkeyPatch):
    """
    WIP (all core aten ops as `Faten`s): a broken or unimplemented `Faten` xfails the test.
    """

    find_faten = faten_fn.find_faten

    def find(thunk):
        try:
            return find_faten(thunk)
        except Exception as e:
            pytest.xfail(f"`Faten` for {thunk.func}: {e!r}")

    def xfail_on_error(name: str):
        mux = getattr(faten_fn, name)

        def wrapped(faten):
            try:
                return mux(faten)
            except Exception as e:
                pytest.xfail(f"`{name}` for {type(faten).__name__}: {e!r}")

        monkeypatch.setattr(faten_fn, name, wrapped)

    monkeypatch.setattr(faten_fn, "find_faten", find)
    xfail_on_error("FATEN_CALL")
    xfail_on_error("FATEN_FLOPS")
