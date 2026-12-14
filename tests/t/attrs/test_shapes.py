# Copyright (c) AIoWay Authors - All Rights Reserved

import numpy as np
import pytest

from aioway.t import Shape, ShapeGlob


def _shapes():
    yield Shape.parse(3, 5, 7)
    yield Shape.parse([3, 5, 7])


def _glob_pairs():
    "Strict (sub, sup) pairs."

    yield (2, 3), (-1, 3)
    yield (-1, 3), (..., 3)
    yield (..., 3), (...,)
    yield (1, ..., 3), (..., 3)
    yield (3, 3), (3, ..., 3)
    yield (), (...,)
    yield (2, 3), (2, -1)
    yield (1, 2, ...), (1, ...)
    yield (..., 3, 4), (..., 4)


def _glob_shapes():
    "(glob, shape, glob matches shape)."

    yield (2, 3), (2, 3), True
    yield (-1, 3), (5, 3), True
    yield (...,), (), True
    yield (-1, ..., 3, 2), (1, 2, 3, 2), True
    yield (-1, 3), (5, 4), False
    yield (-1, 3), (3,), False
    yield (-1, ..., 3, 2), (3, 2), False
    yield (), (), True
    yield (), (1,), False
    yield (2, ...), (2,), True
    yield (3, ..., 3), (3, 3), True
    yield (3, ..., 3), (3,), False


def _match_cases():
    yield (1, ..., 2), (1, 2), [((),)]
    yield (1, ..., 2), (1, 5, 6, 2), [((5, 6),)]
    yield (...,), (4, 5), [((4, 5),)]
    yield (-1, 3), (5, 3), [()]
    yield (-1, 3), (5, 4), []
    yield (1, ..., 2), (2,), []
    yield (..., 3, ...), (3, 1, 3), [((), (1, 3)), ((3, 1), ())]


class TestShape:
    @pytest.fixture(params=_shapes())
    def shape(self, request: pytest.FixtureRequest) -> Shape:
        return request.param

    def test_shape_getitem(self, shape: Shape):
        assert shape[0] == 3
        assert shape[1] == 5
        assert shape[2] == 7

    def test_shape_size(self, shape: Shape):
        assert shape.numel() == 3 * 5 * 7

    def test_shape_ndim(self, shape: Shape):
        assert shape.ndim == 3

    def test_shape_no_fail(self, shape: Shape):
        "Ensure that shapes do not crash when the other type is not recognized."

        assert shape != object()

    def test_shape_ndarray(self, shape: Shape):
        assert shape == np.array([3, 5, 7])
        assert shape != np.array([[3, 5, 7]])


@pytest.mark.parametrize("dims", [(-1,), (3, -1)])
def test_neg_dim(dims):
    with pytest.raises(ValueError):
        Shape.parse(dims)


def test_zero_dim():
    assert Shape.parse(0, 3) == (0, 3)


class TestShapeGlob:
    """
    The tests for shape globs.

    Since the implementation may be delicate,
    the test aims for 100% coverage and are clear to read,
    s.t. you wouldn't need to read the code.
    """

    def test_le(self, glob_pair):
        sub, sup = glob_pair
        assert sub <= sup

    def test_not_ge(self, glob_pair):
        sub, sup = glob_pair
        assert not sup <= sub

    def test_contains(self, glob_shape):
        glob, shape, matches = glob_shape
        assert (shape in glob) == matches

    @pytest.mark.parametrize(
        "dims, fixed",
        [((), True), ((-1, 3), True), ((...,), False), ((1, ..., 2), False)],
    )
    def test_fixed_ndim(self, dims, fixed):
        assert ShapeGlob(dims).fixed_ndim == fixed

    @pytest.mark.parametrize("dims, shape, matched", _match_cases())
    def test_match(self, dims, shape, matched):
        assert ShapeGlob(dims).match(shape) == matched

    @pytest.fixture(params=_glob_pairs())
    def glob_pair(self, request: pytest.FixtureRequest) -> tuple[ShapeGlob, ShapeGlob]:
        sub, sup = request.param
        return ShapeGlob(sub), ShapeGlob(sup)

    @pytest.fixture(params=_glob_shapes())
    def glob_shape(
        self, request: pytest.FixtureRequest
    ) -> tuple[ShapeGlob, Shape, bool]:
        glob, shape, matches = request.param
        return ShapeGlob(glob), Shape.parse(shape), matches
