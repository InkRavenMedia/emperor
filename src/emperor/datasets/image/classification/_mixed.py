"""Sample-level mixing for image-only source and local-class prediction."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import islice, pairwise, zip_longest
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import (
    BatchSampler,
    ConcatDataset,
    DataLoader,
    Dataset,
    default_collate,
)
from torchvision.transforms import functional as TF

from ._imagenet32 import ImageNet32
from ._joint import JointImageClassificationWithSVHN, _GlobalBatchSampler
from ._stl10 import STL10, STL10Unlabeled


class _TaggedImages(Dataset):
    def __init__(self, images: Dataset, dataset_id: int):
        self.images = images
        self.dataset_id = dataset_id

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image, local_class_id = self.images[index]
        return image, self.dataset_id, int(local_class_id)


class _MixedImages(ConcatDataset):
    def __init__(
        self, splits: dict[str, Dataset], source_names: Sequence[str] | None = None
    ):
        ordered_sources = tuple(splits) if source_names is None else source_names
        super().__init__(
            _TaggedImages(splits[name], dataset_id)
            for dataset_id, name in enumerate(ordered_sources)
            if name in splits
        )

    def evaluation_indices(self) -> Iterator[int]:
        ranges = [
            range(start, end) for start, end in pairwise([0, *self.cumulative_sizes])
        ]
        for source_round in zip_longest(*ranges):
            yield from (index for index in source_round if index is not None)

    def __getitem__(self, indices: int | Sequence[int]):
        if isinstance(indices, int):
            return super().__getitem__(indices)
        if not indices:
            # A global tail can give this rank zero samples.
            return (
                torch.empty(0, 3, 32, 32),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )
        return tuple(default_collate([self[index] for index in indices]))


class _MixedBatchSampler(_GlobalBatchSampler):
    start_batch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.global_batch_size)

    def __iter__(self) -> Iterator[Sequence[int]]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = self.dataset.evaluation_indices()
        batches = BatchSampler(indices, self.global_batch_size, drop_last=False)
        for batch in islice(batches, self.start_batch, None):
            yield batch[self.rank :: self.num_replicas]


class _MixedTrainLoader(DataLoader):
    """Checkpoint batches delivered to Lightning, independent of worker prefetch."""

    _epoch = 0
    _delivered = 0
    _restoring = False

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self._epoch, "batches_delivered": self._delivered}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self._epoch = state["epoch"]
        self._delivered = state["batches_delivered"]
        self._restoring = True
        self.sampler.set_epoch(self._epoch)

    def __iter__(self):
        # Lightning sets the sampler epoch after constructing its first iterator.
        # Delay worker creation until the first request so it sees the restored epoch.
        epoch = self.sampler.epoch
        if not self._restoring or self._epoch != epoch:
            self._delivered = 0
        self.sampler.start_batch = self._delivered
        self._restoring = False
        self._epoch = epoch
        for batch in super().__iter__():
            self._delivered += 1
            yield batch


class MixedImageClassification(JointImageClassificationWithSVHN):
    """Five shared source scores followed by 100 shared local-class scores."""

    test_sources: tuple[str, ...] = tuple(JointImageClassificationWithSVHN.sources)
    _split_type = _MixedImages
    _sampler_type = _MixedBatchSampler
    _train_loader_type = _MixedTrainLoader
    num_classes = (
        len(JointImageClassificationWithSVHN.sources)
        + JointImageClassificationWithSVHN.num_classes
    )

    def __init__(
        self,
        batch_size: int,
        seed: int | None = None,
        *,
        source_names: tuple[str, ...] | None = None,
    ) -> None:
        self.sources = self.selected_sources(source_names)
        self.test_sources = tuple(
            name for name in self.test_sources if name in self.sources
        )
        self.num_classes = len(self.sources) + max(
            source.num_classes for source in self.sources.values()
        )
        super().__init__(batch_size, seed)

    @classmethod
    def selected_sources(cls, source_names: tuple[str, ...] | None) -> dict[str, type]:
        if source_names is None:
            return dict(cls.sources)
        if not source_names:
            raise ValueError("Select at least one mixed image source.")
        requested = set(source_names)
        if len(requested) != len(source_names):
            raise ValueError("Mixed image source names must not contain duplicates.")
        unknown = requested.difference(cls.sources)
        if unknown:
            raise ValueError(
                f"Unknown mixed image sources {', '.join(sorted(unknown))}. "
                f"Choose from {', '.join(cls.sources)}."
            )
        return {
            name: source for name, source in cls.sources.items() if name in requested
        }

    def _supported_stages(self) -> frozenset[str]:
        stages = super()._supported_stages()
        return stages if self.test_sources else stages.difference(("test",))

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "source_names": tuple(self.sources)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if "source_names" in state_dict or "run_seed" in state_dict:
            saved_sources = state_dict.get("source_names", tuple(type(self).sources))
            active_sources = tuple(self.sources)
            if saved_sources != active_sources:
                raise ValueError(
                    f"Mixed image checkpoint sources {saved_sources!r} do not match "
                    f"the selected sources {active_sources!r}."
                )
        super().load_state_dict(state_dict)

    @staticmethod
    def preprocess_image(image: Image.Image | Tensor) -> Tensor:
        """Convert a raw image to 3×32×32 using the same fixed scale for all sources."""
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            if image.size == (28, 28):
                image = TF.pad(image, 2, fill=0)
            elif image.size != (32, 32):
                image = TF.resize(image, [32, 32])
            image = TF.to_tensor(image)
        return TF.normalize(image, mean=(0.5,) * 3, std=(0.5,) * 3)

    def _source(self, source_type, seed):
        return super()._source(source_type, seed, image_transform=self.preprocess_image)


class MixedImageClassificationExtended(MixedImageClassification):
    """Seven labeled image sources with the original five source IDs preserved."""

    sources = {
        **MixedImageClassification.sources,
        "image-net32": ImageNet32,
        "stl10": STL10,
    }
    test_sources = (*MixedImageClassification.test_sources, "stl10")
    num_classes = len(sources) + max(source.num_classes for source in sources.values())

    def _setup_test(self) -> None:
        splits = {}
        for name in self.test_sources:
            source = self._source(self.sources[name], self._seed_for_run())
            source.setup("test")
            splits[name] = source.test
        self.test = self._split_type(splits, tuple(self.sources))


class MixedImagePretrainingExtended(MixedImageClassificationExtended):
    """The extended image mix with STL-10's official unlabeled split."""

    sources = {**MixedImageClassificationExtended.sources, "stl10": STL10Unlabeled}
    test_sources = ()

    def __init__(
        self,
        batch_size: int,
        seed: int | None = None,
        *,
        source_names: tuple[str, ...] | None = None,
        labeled_only: bool = False,
    ) -> None:
        super().__init__(batch_size, seed, source_names=source_names)
        if labeled_only and self.sources.keys() == {"stl10"}:
            raise ValueError("A labeled-only image mix requires a labeled source.")
        self.labeled_only = labeled_only

    def _setup_fit(self) -> None:
        super()._setup_fit()
        if self.labeled_only and "stl10" in self.sources:
            # Keep the native source splits and dense source IDs. Only the fit
            # sampler's concatenation excludes the unlabeled source.
            labeled_splits = {
                name: source.images
                for name, source in zip(self.sources, self.train.datasets, strict=True)
                if name != "stl10"
            }
            self.train = self._split_type(labeled_splits, tuple(self.sources))

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        if self.labeled_only:
            state["labeled_only"] = True
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("labeled_only", False) != self.labeled_only:
            raise ValueError("Mixed image checkpoint labeled-only fit setting differs.")
        super().load_state_dict(state_dict)
