import pytest
import torch

from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
    MixedImagePretrainingExtended,
)
from tests.support.dataset_metadata import offline_dataset_metadata


def test_mixed_image_class_vocabulary_preserves_every_local_label():
    class_counts = (10, 10, 10, 100, 10, 1000)
    source_ids = torch.repeat_interleave(torch.arange(6), torch.tensor(class_counts))
    local_class_ids = torch.cat([torch.arange(count) for count in class_counts])

    assert MIXED_IMAGE_CLASS_VOCABULARY == "mixed-image-classes-v1"
    assert MIXED_IMAGE_CLASS_COUNT == 1140
    torch.testing.assert_close(
        MixedImagePretrainingExtended.class_targets(source_ids, local_class_ids),
        torch.arange(1140),
    )


def test_mixed_image_native_splits_supply_canonical_source_ids(tmp_path):
    with offline_dataset_metadata(
        MixedImagePretrainingExtended, tmp_path, seed=29
    ) as data:
        data.setup("fit")
        assert (
            tuple(data.sources)
            == MIXED_IMAGE_CLASS_SOURCE_NAMES
            == (
                "mnist",
                "fashion-mnist",
                "cifar10",
                "cifar100",
                "svhn",
                "image-net32",
                "stl10",
            )
        )
        assert data.resolved_metadata.num_classes == 1007
        for split in (data.train, data.val):
            _, source_ids, local_class_ids = split[[0, *split.cumulative_sizes[:-1]]]
            assert isinstance(source_ids, torch.Tensor)
            assert isinstance(local_class_ids, torch.Tensor)
            torch.testing.assert_close(source_ids, torch.arange(7))
            targets = MixedImagePretrainingExtended.class_targets(
                source_ids, local_class_ids
            )
            offsets = torch.tensor([0, 10, 20, 30, 130, 140])
            torch.testing.assert_close(targets[:-1], offsets + local_class_ids[:-1])
            assert local_class_ids[-1] == targets[-1] == -1


def test_mixed_image_class_targets_accept_an_empty_rank():
    empty = torch.empty(0, dtype=torch.long)
    torch.testing.assert_close(
        MixedImagePretrainingExtended.class_targets(empty, empty), empty
    )


def test_classification_fit_excludes_unlabeled_rows_and_preserves_native_splits(
    tmp_path,
):
    with offline_dataset_metadata(
        MixedImagePretrainingExtended, tmp_path, seed=29
    ) as full:
        full.setup("fit")
        labeled = MixedImagePretrainingExtended(
            batch_size=13, seed=29, labeled_only=True
        )
        labeled.root = full.root
        labeled.num_workers = 0
        labeled.setup("fit")

        assert tuple(labeled.sources) == tuple(full.sources)
        assert len(labeled.train) == len(full.train) - len(full.train.datasets[-1])
        assert len(labeled.val) == len(full.val)
        for split, expected in ((labeled.train, full.train), (labeled.val, full.val)):
            rows = list(range(len(split)))
            torch.testing.assert_close(split[rows], expected[rows])

        loader = labeled.train_dataloader()
        loader.sampler.set_epoch(3)
        iterator = iter(loader)
        first = next(iterator)
        state = loader.state_dict()
        remaining = list(iterator)
        for _, source_ids, local_class_ids in (first, *remaining):
            assert (
                MixedImagePretrainingExtended.class_targets(source_ids, local_class_ids)
                >= 0
            ).all()
        assert full.train.datasets[-1][0][1:] == (6, -1)

        resumed = MixedImagePretrainingExtended(batch_size=13, labeled_only=True)
        resumed.root = labeled.root
        resumed.num_workers = 0
        resumed.setup("fit")
        resumed.load_state_dict(labeled.state_dict())
        replay = resumed.train_dataloader()
        replay.load_state_dict(state)
        for actual, expected in zip(replay, remaining, strict=True):
            torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="labeled-only"):
            full.load_state_dict(labeled.state_dict())


@pytest.mark.parametrize(
    ("source_id", "label", "message"),
    [
        (-1, 0, "source IDs"),
        (7, 0, "source IDs"),
        (0, -1, "local class IDs"),
        (0, 10, "local class IDs"),
        (5, 1000, "local class IDs"),
        (6, 0, "local class IDs"),
    ],
)
def test_mixed_image_class_targets_reject_invalid_ids(source_id, label, message):
    with pytest.raises(ValueError, match=message):
        MixedImagePretrainingExtended.class_targets(
            torch.tensor([source_id]), torch.tensor([label])
        )


@pytest.mark.parametrize(
    ("sources", "labels"),
    (
        (torch.tensor([[0]]), torch.tensor([[1]])),
        (torch.tensor([0]), torch.tensor([1, 2])),
        (torch.tensor([0.0]), torch.tensor([1])),
        (torch.tensor([0]), torch.tensor([1.0])),
        (torch.tensor([0]), torch.empty(1, dtype=torch.long, device="meta")),
    ),
)
def test_mixed_targets_require_matching_integer_vectors(
    sources: torch.Tensor, labels: torch.Tensor
):
    with pytest.raises(ValueError, match="matching int64 vectors"):
        MixedImagePretrainingExtended.class_targets(sources, labels)


def test_invalid_checkpoint_preserves_sources_and_rejects_before_reseeding():
    data = MixedImagePretrainingExtended(2, seed=8, source_names=("mnist", "svhn"))
    before = data.state_dict()
    invalid = {**before, "run_seed": True, "source_names": ("svhn", "mnist")}
    snapshot = dict(invalid)
    with pytest.raises(ValueError, match="do not match the selected sources"):
        data.load_state_dict(invalid)
    assert data.state_dict() == before
    assert invalid == snapshot
