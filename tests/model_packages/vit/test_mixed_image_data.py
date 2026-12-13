import pytest
import torch
from PIL import Image

from emperor.datasets.image.classification import (
    ImageNet32,
    JointImageClassificationWithSVHN,
    MixedImageClassification,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
)
from tests.support.dataset_metadata import (
    _OfflineVisionDataset,
    offline_dataset_metadata,
)


def test_mixed_samples_and_full_pass_splits(tmp_path):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=29) as data:
        data.batch_size = 13
        data.setup()
        assert tuple(data.sources) == (
            "mnist",
            "fashion-mnist",
            "cifar10",
            "cifar100",
            "svhn",
        )
        assert data.resolved_metadata.num_classes == 105
        for split, loader in (
            (data.train, data.train_dataloader()),
            (data.val, data.val_dataloader()),
            (data.test, data.test_dataloader()),
        ):
            schedule = list(loader.sampler)
            assert sorted(i for batch in schedule for i in batch) == list(
                range(len(split))
            )
            for indices, batch in zip(schedule, loader, strict=True):
                images, dataset_ids, labels = batch
                assert images.shape == (len(indices), 3, 32, 32)
                assert dataset_ids.dtype == labels.dtype == torch.long
                for position, index in enumerate(indices):
                    image, dataset_id, label = split[index]
                    torch.testing.assert_close(image, images[position])
                    assert dataset_id == dataset_ids[position].item()
                    assert label == labels[position].item()
            # The first sample from each source keeps its local class label.
            for dataset_id, start in enumerate([0, *split.cumulative_sizes[:-1]]):
                image, source_id, label = split[start]
                source_image, source_label = split.datasets[dataset_id].images[0]
                assert (source_id, label) == (dataset_id, source_label)
                torch.testing.assert_close(image, source_image)
        _, first_sources, _ = next(iter(data.train_dataloader()))
        assert first_sources.unique().numel() > 1
        digit_image, _, _ = data.train[0]
        torch.testing.assert_close(digit_image[0], digit_image[2])
        assert (digit_image[..., :2, :] == -1).all()
        assert data.train.datasets[-1].images.datasets[-1].split == "extra"
        assert data.test.datasets[-1].images.split == "test"


@pytest.mark.parametrize(
    ("dataset_type", "stl_split", "stl_size"),
    [
        (MixedImageClassificationExtended, "train", 40),
        (MixedImagePretrainingExtended, "unlabeled", 50),
    ],
)
def test_extended_mix_preserves_source_ids_and_splits(
    tmp_path, dataset_type, stl_split, stl_size
):
    with offline_dataset_metadata(dataset_type, tmp_path, seed=29) as data:
        data.setup()
        assert tuple(data.sources) == (
            *MixedImageClassification.sources,
            "image-net32",
            "stl10",
        )
        assert data.resolved_metadata.num_classes == 1007

        assert len(data.train.datasets[5]) == 20
        validation = data.val.datasets[5]
        assert len(validation) == 2
        image, source_id, label = validation[0]
        assert (source_id, label) == (5, 999)
        torch.testing.assert_close(
            image[:, 1, 2], torch.tensor([31, 127, 255]) * (2 / 255) - 1
        )

        training_stl = data.train.datasets[6].images
        validation_stl = data.val.datasets[6].images
        assert training_stl.dataset.split == validation_stl.dataset.split == stl_split
        assert set(training_stl.indices).isdisjoint(validation_stl.indices)
        assert set(training_stl.indices) | set(validation_stl.indices) == set(
            range(stl_size)
        )
        image, source_id, label = data.val.datasets[6][0]
        assert image.shape == (3, 32, 32)
        assert ((-1 <= image) & (image <= 1)).all()
        assert source_id == 6

        if dataset_type is MixedImageClassificationExtended:
            assert 0 <= label < 10
            assert data.test_sources == (
                *MixedImageClassification.test_sources,
                "stl10",
            )
            samples = [batch for _, batch, _ in data.test_dataloader()]
            assert torch.cat(samples).unique().tolist() == [0, 1, 2, 3, 4, 6]
            assert data.test.datasets[-1].images.split == "test"
        else:
            assert label == -1
            assert not data.supports_test
            with pytest.raises(NotImplementedError, match="test"):
                data.setup("test")


@pytest.mark.parametrize(
    ("dataset_type", "test_sources"),
    [
        (MixedImageClassificationExtended, ("mnist", "stl10")),
        (MixedImagePretrainingExtended, ()),
    ],
)
def test_source_subset_uses_canonical_order_across_splits(
    tmp_path, dataset_type, test_sources
):
    with offline_dataset_metadata(dataset_type, tmp_path, seed=29) as fixture:
        requested = ("stl10", "image-net32", "mnist")
        data = dataset_type(batch_size=3, seed=29, source_names=requested)
        data.root = fixture.root
        data.num_workers = fixture.num_workers
        data.setup()

        assert tuple(data.sources) == ("mnist", "image-net32", "stl10")
        assert data.test_sources == test_sources
        assert data.resolved_metadata.num_classes == 1003
        for split in (data.train, data.val):
            assert [dataset.dataset_id for dataset in split.datasets] == [0, 1, 2]
        if test_sources:
            assert [dataset.dataset_id for dataset in data.test.datasets] == [0, 2]
        else:
            assert not data.supports_test


def test_imagenet_only_subset_has_no_test_stage(tmp_path):
    with offline_dataset_metadata(ImageNet32, tmp_path, seed=29) as fixture:
        data = MixedImageClassificationExtended(
            batch_size=2, source_names=("image-net32",)
        )
        data.root = fixture.root
        data.num_workers = fixture.num_workers
        data.setup()

        assert len(data.train) == 20
        assert len(data.val) == 2
        assert data.resolved_metadata.num_classes == 1001
        assert not data.supports_test
        with pytest.raises(NotImplementedError, match="test"):
            data.setup("test")


@pytest.mark.parametrize(
    ("source_names", "message"),
    [
        ((), "at least one"),
        (("mnist", "mnist"), "duplicates"),
        (("stl10",), "Unknown mixed image sources stl10"),
    ],
)
def test_invalid_source_subset_is_rejected(source_names, message):
    with pytest.raises(ValueError, match=message):
        MixedImageClassification(batch_size=2, source_names=source_names)


def test_checkpoint_rejects_replacing_sources_with_same_width():
    data = MixedImageClassification(batch_size=2, source_names=("mnist", "cifar10"))
    resumed = MixedImageClassification(
        batch_size=2, source_names=("fashion-mnist", "cifar10")
    )
    assert data.num_classes == resumed.num_classes == 12
    resumable_state = data.state_dict()
    assert resumable_state["source_names"] == ("mnist", "cifar10")
    with pytest.raises(ValueError, match="checkpoint sources"):
        resumed.load_state_dict(resumable_state)
    with pytest.raises(ValueError, match="checkpoint sources"):
        resumed.load_state_dict({"run_seed": 29})
    resumed.load_state_dict({})


def test_raw_image_preprocessing_matches_all_sources_and_stages(tmp_path, monkeypatch):
    gray = Image.new("L", (28, 28), 0)
    gray.putpixel((3, 5), 255)
    gray_on_rgb = Image.new("RGB", (32, 32))
    gray_on_rgb.paste(gray.convert("RGB"), (2, 2))
    rgb = gray_on_rgb.copy()
    rgb.putpixel((1, 0), (0, 128, 255))

    preprocess = MixedImageClassification.preprocess_image
    expected_gray = preprocess(gray)
    expected_rgb = preprocess(rgb)
    torch.testing.assert_close(expected_gray, preprocess(gray_on_rgb), rtol=0, atol=0)
    assert (expected_gray[:, 7, 5] == 1).all()
    assert (expected_gray[:, :2, :] == -1).all()
    torch.testing.assert_close(expected_rgb[:, 0, 1], torch.tensor([-1, 1 / 255, 1]))

    def sample(self, index):
        image = gray if self.spec.mode == "L" else rgb
        return self.transform(image), index % self.spec.num_classes

    monkeypatch.setattr(_OfflineVisionDataset, "__getitem__", sample)
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=5) as data:
        data.setup()
        for split in (data.train, data.val, data.test):
            for start in [0, *split.cumulative_sizes[:-1]]:
                image, source_id, _ = split[start]
                expected = expected_gray if source_id < 2 else expected_rgb
                torch.testing.assert_close(image, expected, rtol=0, atol=0)
        svhn_extra = data.train.datasets[-1].images.datasets[-1]
        torch.testing.assert_close(svhn_extra[0][0], expected_rgb, rtol=0, atol=0)

    with offline_dataset_metadata(
        JointImageClassificationWithSVHN, tmp_path, seed=5
    ) as joint:
        joint.setup("test")
        for name, mean, std in (
            ("mnist", 0.1307, 0.3081),
            ("fashion-mnist", 0.2860, 0.3530),
        ):
            image, _ = joint.test.splits[name][0]
            assert torch.allclose(image[:, :2, :], torch.tensor(-mean / std))


def test_evaluation_cycles_sources_until_each_split_is_exhausted(tmp_path):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=29) as data:
        # Six crosses the boundary between two rounds of the five sources.
        data.batch_size = 6
        data.setup()
        for split, loader in (
            (data.val, data.val_dataloader()),
            (data.test, data.test_dataloader()),
        ):
            draws = [index for batch in loader.sampler for index in batch]
            assert draws[:5] == [0, *split.cumulative_sizes[:-1]]
            loader.sampler.set_epoch(3)
            assert draws == [index for batch in loader.sampler for index in batch]
            source_ids = [
                source for _, sources, _ in loader for source in sources.tolist()
            ]
            if split is data.val:
                # The fixture has 2 MNIST validation images and 4 from each other source.
                assert source_ids == list(range(5)) * 2 + [1, 2, 3, 4] * 2
            else:
                assert source_ids == list(range(5)) * 12


def test_checkpoint_requires_current_source_identity():
    data = MixedImageClassification(batch_size=2)
    data.load_state_dict({})
    data.load_state_dict(data.state_dict())
    with pytest.raises(ValueError, match="source_names"):
        data.load_state_dict({"run_seed": 123})
    with pytest.raises(ValueError, match="source_names"):
        data.load_state_dict({"unknown": 123})
    assert data.state_dict() == {"source_names": tuple(data.sources)}


def test_unseeded_resume_replays_splits_and_epoch_shuffle(tmp_path):
    with offline_dataset_metadata(
        MixedImageClassification, tmp_path, seed=None
    ) as data:
        data.setup("fit")
        sampler = data.train_dataloader().sampler
        first = list(sampler)
        sampler.set_epoch(1)
        second = list(sampler)
        assert first != second
        resumed = MixedImageClassification(batch_size=data.batch_size)
        resumed.root = data.root
        resumed.setup("fit")
        state = data.state_dict()
        resumed.load_state_dict(state)
        assert [source.images.indices for source in data.val.datasets] == [
            source.images.indices for source in resumed.val.datasets
        ]
        restored_sampler = resumed.train_dataloader().sampler
        restored_sampler.set_epoch(1)
        assert list(restored_sampler) == second


def test_training_loader_restores_delivered_batches_with_prefetch(tmp_path):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=3) as data:
        data.batch_size = 13
        data.num_workers = 2
        data.setup("fit")
        loader = data.train_dataloader()
        loader.sampler.set_epoch(2)
        iterator = iter(loader)
        next(iterator)
        next(iterator)
        state = loader.state_dict()
        expected = list(iterator)
        assert len(expected) == len(loader) - 2

        resumed = data.train_dataloader()
        resumed.load_state_dict(state)
        assert len(resumed) == len(loader)
        for actual, original in zip(resumed, expected, strict=True):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)

        # A checkpoint at an epoch boundary starts the next epoch at its first sample.
        completed_epoch = resumed.state_dict()
        resumed = data.train_dataloader()
        resumed.load_state_dict(completed_epoch)
        resumed.sampler.set_epoch(3)
        loader.sampler.set_epoch(3)
        for actual, original in zip(resumed, loader, strict=True):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_distributed_global_batches_cover_the_tail_once(tmp_path, monkeypatch):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=3) as data:
        data.batch_size = 7
        data.setup("validate")
        global_batches = list(data.val_dataloader().sampler)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 5)
        for rank in range(5):
            monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
            loader = data.val_dataloader()
            for indices, shard, (images, sources, labels) in zip(
                global_batches, loader.sampler, loader, strict=True
            ):
                assert list(shard) == list(indices[rank::5])
                assert images.shape == (len(shard), 3, 32, 32)
                assert sources.shape == labels.shape == (len(shard),)
        assert len(global_batches[-1]) < 5


@pytest.mark.parametrize(
    "dataset_type", (MixedImageClassification, MixedImagePretrainingExtended)
)
def test_invalid_checkpoint_fields_never_replace_an_existing_seed(dataset_type):
    data = dataset_type(batch_size=2)
    state = {**data.state_dict(), "run_seed": 0}
    data.load_state_dict(state)
    data.load_state_dict(state)
    for invalid in (
        {"run_seed": False},
        {"run_seed": 0.0},
        {"run_seed": None},
        {"run_seed": -(2**63) - 1},
        {"run_seed": 2**64},
        {"labeled_only": 0},
        {"unknown": True},
    ):
        with pytest.raises(ValueError):
            data.load_state_dict({**state, **invalid})
        assert data.state_dict() == state


def test_labeled_only_rejects_unlabeled_selection_and_accepts_empty_state():
    with pytest.raises(ValueError, match="labeled source"):
        MixedImagePretrainingExtended(
            batch_size=2, source_names=("stl10",), labeled_only=True
        )
    data = MixedImagePretrainingExtended(batch_size=2, labeled_only=True)
    data.load_state_dict({})
    data.load_state_dict(data.state_dict())
    assert data.state_dict()["labeled_only"] is True


def test_restore_after_iterator_creation_preserves_the_next_batch(tmp_path):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=0) as data:
        data.batch_size = 13
        data.num_workers = 0
        data.setup("fit")
        loader = data.train_dataloader()
        loader.sampler.set_epoch(5)
        iterator = iter(loader)
        next(iterator)
        next(iterator)
        delivered = loader.state_dict()
        assert delivered == {"epoch": 5, "batches_delivered": 2}
        resumed = data.train_dataloader()
        pending = iter(resumed)
        resumed.load_state_dict(delivered)
        for actual, expected in zip(pending, iterator, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert resumed.state_dict()["batches_delivered"] == len(resumed)


def test_invalid_delivery_counts_are_rejected_before_iteration(tmp_path):
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=0) as data:
        data.setup("fit")
        loader = data.train_dataloader()
        initial = loader.state_dict()
        for state in (
            {"epoch": 5},
            {"epoch": -1, "batches_delivered": 1},
            {"epoch": False, "batches_delivered": 0},
            {"epoch": 5, "batches_delivered": -1},
            {"epoch": 5, "batches_delivered": 0.0},
            {"epoch": 5, "batches_delivered": len(loader) + 1},
        ):
            with pytest.raises(ValueError):
                loader.load_state_dict(state)
            assert loader.state_dict() == initial
            assert loader.sampler.epoch == 0
