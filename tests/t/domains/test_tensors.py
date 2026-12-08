# Copyright (c) AIoWay Authors - All Rights Reserved

import pytest
import tensordict as td
import torch

from aioway.t import (
    AnyDomain,
    AxisOrdering,
    DTypeFamilyMixin,
    FloatTensorDomain,
    IntTensorDomain,
    InvalidValueForDomain,
    LeafTNode,
    RangeMixin,
    RequiresGradMixin,
    ScoreTensorDomain,
    ShapeGlob,
    SizedListDomain,
    TDictDomain,
    TensorDomain,
    TensorItemDomain,
    TensorListDomain,
    TList,
    TListDomain,
    TNodeDomain,
    TSet,
    TSetDomain,
    WrongNdim,
    fake_mode,
    grid_of,
    image,
    sized_image,
    sized_video,
    video,
    wave,
)

TEMPORAL = AxisOrdering.TEMPORAL
SPATIAL = AxisOrdering.SPATIAL


def _leaf() -> LeafTNode:
    data = td.TensorDict(x=torch.rand(2, 3), batch_size=[2])
    return LeafTNode(data=data, batch_size=[2])


def _fake(*shape: int) -> torch.Tensor:
    with fake_mode():
        return torch.empty(*shape)


class TestExtends:
    def test_equal_domains_same_type(self):
        assert SizedListDomain(length=4) == SizedListDomain(length=4)
        assert len({SizedListDomain(length=4), SizedListDomain(length=4)}) == 1
        assert SizedListDomain(length=4) != SizedListDomain(length=5)

    @pytest.mark.parametrize(
        "domain, ancestor",
        [
            (sized_image(3, 4, 5), sized_image(3, 4, 5)),
            (sized_image(3, 4, 5), image()),
            (sized_image(3, 4, 5), TensorDomain()),
            (sized_video(2, 3, 4, 5), video()),
            (TensorListDomain(ordering=TEMPORAL), TensorListDomain()),
            (TensorListDomain(ordering=SPATIAL), TensorListDomain()),
            (TensorListDomain(ordering=TEMPORAL), TensorListDomain(ordering=SPATIAL)),
            (
                SizedListDomain(ordering=SPATIAL, length=4),
                TensorListDomain(ordering=SPATIAL),
            ),
            (SizedListDomain(ordering=SPATIAL, length=4), SizedListDomain(length=4)),
            (
                TensorListDomain(TensorListDomain(ordering=SPATIAL)),
                TensorListDomain(TensorListDomain()),
            ),
            (grid_of(), TensorListDomain(TensorListDomain())),
            (sized_video(2, 3, 4, 5), video()),
            (video(), AnyDomain()),
            (TensorItemDomain(), TensorDomain()),
            (TListDomain(FloatTensorDomain()), TListDomain()),
            (TListDomain(ordering=TEMPORAL), TListDomain()),
            (TSetDomain(FloatTensorDomain()), TSetDomain()),
            (wave(16000), TensorListDomain(ordering=TEMPORAL)),
            (wave(16000), TensorDomain()),
            (
                TNodeDomain(TDictDomain.from_mapping({"x": FloatTensorDomain()})),
                TNodeDomain(),
            ),
        ],
    )
    def test_sub_domain(self, domain, ancestor):
        assert domain.is_sub(ancestor)

    @pytest.mark.parametrize(
        "domain, other",
        [
            (image(), sized_image(3, 4, 5)),
            (sized_image(3, 4, 5), sized_image(3, 5, 4)),
            (sized_image(3, 4, 5), video()),
            (TensorListDomain(ordering=SPATIAL), TensorListDomain(ordering=TEMPORAL)),
            (TensorListDomain(), TensorListDomain(ordering=TEMPORAL)),
            (
                SizedListDomain(ordering=SPATIAL, length=4),
                SizedListDomain(ordering=SPATIAL, length=5),
            ),
            (TensorListDomain(TensorListDomain()), grid_of()),
            (TensorDomain(), TensorListDomain()),
            (TListDomain(), TensorDomain()),
            (TListDomain(), TensorListDomain()),
            (wave(16000), wave(8000)),
            (TensorListDomain(ordering=TEMPORAL), wave(16000)),
        ],
    )
    def test_not_sub_domain(self, domain, other):
        assert not domain.is_sub(other)


class TestShape:
    def test_sized_image(self):
        assert sized_image(3, 4, 5).shape == (3, 4, 5)
        assert sized_image(3, 4, 5).ndim == 3

    def test_sized_video(self):
        assert sized_video(2, 3, 4, 5).shape == (2, 3, 4, 5)

    def test_item(self):
        assert TensorItemDomain().shape == ()
        assert SizedListDomain(length=2).shape == (2,)

    @pytest.mark.parametrize("batch", [(), (2,), (6, 2)])
    def test_batch_size_of(self, batch):
        value = torch.rand(*batch, 3, 4, 5)
        assert sized_image(3, 4, 5).batch_size_of(value) == batch

    @pytest.mark.parametrize(
        "dims, shape, batch",
        [
            ((..., 3), (8, 4, 3), (8, 4)),
            ((2, ..., 3), (8, 2, 4, 3), (8,)),
        ],
    )
    def test_batch_lazy_glob(self, dims, shape, batch):
        assert _glob_domain(ShapeGlob(dims)).batch_size_of(torch.rand(*shape)) == batch

    def test_batch_any_glob(self):
        assert TensorDomain().batch_size_of(torch.rand(8, 4, 3)) == (8, 4, 3)

    def test_batch_tdict(self):
        value = td.TensorDict({"a": torch.rand(2, 3, 5)}, batch_size=[2, 3])
        assert TDictDomain().batch_size_of(value) == (2, 3)

    def test_batch_mismatch(self):
        with pytest.raises(WrongNdim):
            sized_image(3, 4, 5).batch_size_of(torch.rand(2, 3, 4, 6))


def _glob_domain(glob: ShapeGlob) -> TensorDomain:
    "A `TensorDomain` whose item shape is `glob`."

    cls = type("_GlobDomain", (TensorDomain,), {"shape_glob": property(lambda _: glob)})
    return cls()


class TestRealValues:
    @pytest.mark.parametrize(
        "domain, value",
        [
            (AnyDomain(), torch.rand(2)),
            (TensorDomain(), torch.rand(2)),
            (TensorListDomain(), torch.rand(2)),
            (TensorListDomain(TensorListDomain()), torch.rand(2, 3)),
            (grid_of(), torch.rand(4, 5)),
            (image(), torch.rand(2, 3, 4, 5)),
            (sized_image(3, 4, 5), torch.rand(2, 3, 4, 5)),
            (sized_image(3, 4, 5), torch.rand(3, 4, 5)),
            (sized_image(3, 4, 5), torch.rand(6, 2, 3, 4, 5)),
            (sized_video(2, 3, 4, 5), torch.rand(1, 2, 3, 4, 5)),
            (TListDomain(FloatTensorDomain()), TList([torch.rand(2), torch.rand(3)])),
            (TSetDomain(FloatTensorDomain()), TSet([torch.rand(2)])),
            (TNodeDomain(TDictDomain.from_mapping({"x": TensorDomain()})), _leaf()),
            (wave(16000), torch.rand(100)),
            (wave(16000), torch.rand(2, 100)),
        ],
    )
    def test_accepts(self, domain, value):
        domain.check(value)
        assert value in domain

    @pytest.mark.parametrize(
        "domain, value",
        [
            (AnyDomain(), "anything"),
            (TensorDomain(), [1, 2]),
            (TensorListDomain(), torch.tensor(1.0)),
            (grid_of(), torch.rand(4)),
            (image(), torch.rand(4, 5)),
            (sized_image(3, 4, 5), torch.rand(2, 3, 5, 4)),
            (video(), torch.rand(3, 4, 5)),
            (sized_video(3, 3, 4, 5), torch.rand(1, 2, 3, 4, 5)),
            (TListDomain(), torch.rand(2)),
            (TListDomain(IntTensorDomain()), TList([torch.rand(2)])),
            (TSetDomain(IntTensorDomain()), TSet([torch.rand(2)])),
            (TNodeDomain(TDictDomain.from_mapping({"y": TensorDomain()})), _leaf()),
            (wave(16000), torch.arange(100)),
            (wave(16000), torch.tensor(1.0)),
        ],
    )
    def test_rejects(self, domain, value):
        with pytest.raises(InvalidValueForDomain):
            domain.check(value)
        assert value not in domain


class TestFakeValues:
    def test_accepts(self):
        image().check(_fake(2, 3, 4, 5))
        sized_image(3, 4, 5).check(_fake(2, 3, 4, 5))
        video().check(_fake(1, 2, 3, 4, 5))

    def test_still_check_shapes(self):
        with pytest.raises(InvalidValueForDomain):
            grid_of().check(_fake(4))

        with pytest.raises(InvalidValueForDomain):
            sized_image(3, 4, 5).check(_fake(2, 3, 5, 4))


# Tensor mixins ====


class _FloatList(DTypeFamilyMixin, TensorListDomain):
    "A float list, to check the mixin composes with lists."


class TestTensorMixins:
    def test_dtype(self):
        DTypeFamilyMixin(family="float").check(torch.rand(2))
        DTypeFamilyMixin(family="int").check(torch.arange(2))

        with pytest.raises(InvalidValueForDomain):
            DTypeFamilyMixin(family="float").check(torch.arange(2))

    def test_dtype_fake(self):
        DTypeFamilyMixin(family="float").check(_fake(2))

    def test_dtype_with_list(self):
        domain = _FloatList(SizedListDomain(length=3), family="float")
        domain.check(torch.rand(2, 3))

        with pytest.raises(InvalidValueForDomain):
            domain.check(torch.arange(6).view(2, 3))

        with pytest.raises(InvalidValueForDomain):
            domain.check(torch.rand(2, 4))

    def test_requires_grad(self):
        RequiresGradMixin(requires_grad=True).check(torch.rand(2, requires_grad=True))
        RequiresGradMixin(requires_grad=False).check(torch.rand(2))

        with pytest.raises(InvalidValueForDomain):
            RequiresGradMixin(requires_grad=True).check(torch.rand(2))

    def test_range(self):
        RangeMixin(low=0, high=1).check(torch.rand(2))

        with pytest.raises(InvalidValueForDomain):
            RangeMixin(low=0, high=1).check(torch.full((2,), 2.0))

    def test_range_fake_skipped(self):
        RangeMixin(low=0, high=1).check(_fake(2))


class TestDtypes:
    def test_int_float(self):
        IntTensorDomain().check(torch.arange(2))
        FloatTensorDomain().check(torch.rand(2))

        with pytest.raises(InvalidValueForDomain):
            IntTensorDomain().check(torch.rand(2))

        with pytest.raises(InvalidValueForDomain):
            FloatTensorDomain().check(torch.arange(2))

    def test_score(self):
        ScoreTensorDomain().check(torch.tensor(1.0))
        ScoreTensorDomain().check(torch.rand(3))
        assert ScoreTensorDomain().is_sub(TensorItemDomain())

        with pytest.raises(InvalidValueForDomain):
            ScoreTensorDomain().check(torch.tensor(1))

    def test_hierarchy(self):
        assert ScoreTensorDomain().is_sub(FloatTensorDomain())
        assert FloatTensorDomain().is_sub(TensorDomain())
        assert not FloatTensorDomain().is_sub(IntTensorDomain())
