"""Sample-level mixing for image-only source and local-class prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from emperor.datasets.image._transforms import transforms

from ._delivery import MixedTrainLoader
from ._imagenet32 import ImageNet32
from ._joint import (
    ImageSource,
    ImageSplit,
    JointImageClassificationWithSVHN,
    SourceTransform,
)
from ._mixed_class_targets import CLASS_COUNTS, CLASS_OFFSETS
from ._sampling import MixedBatchSampler
from ._stl10 import STL10, STL10Unlabeled

_MixedSample = tuple[Tensor, int, int]
_MixedBatch = tuple[Tensor, Tensor, Tensor]
_pad = transforms.Pad(2)
_resize = transforms.Resize((32, 32))
_to_tensor = transforms.ToTensor()
_normalize = transforms.Normalize((0.5,) * 3, (0.5,) * 3)


class _TaggedImages(Dataset[_MixedSample]):
    def __init__(self, images: ImageSplit, dataset_id: int) -> None:
        self.images = images
        self.dataset_id = dataset_id

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> _MixedSample:
        image, local_class_id = self.images[index]
        return image, self.dataset_id, int(local_class_id)


class _MixedImages(Dataset[_MixedSample | _MixedBatch]):
    def __init__(
        self, splits: Mapping[str, ImageSplit], source_names: Sequence[str]
    ) -> None:
        self.datasets = [
            _TaggedImages(splits[name], dataset_id)
            for dataset_id, name in enumerate(source_names)
            if name in splits
        ]
        self._images = ConcatDataset[_MixedSample](self.datasets)
        self.cumulative_sizes = self._images.cumulative_sizes

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, indices: int | Sequence[int]) -> _MixedSample | _MixedBatch:
        if isinstance(indices, int):
            return self._images[indices]
        if not indices:
            # A global tail can give this rank zero samples.
            return (
                torch.empty(0, 3, 32, 32),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )
        images, sources, labels = zip(
            *(self._images[index] for index in indices), strict=True
        )
        return (
            torch.stack(images),
            torch.tensor(sources, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def loader(
        self,
        batch_size: int,
        train: bool,
        seed: int,
        num_workers: int,
        generator: torch.Generator | None,
    ) -> DataLoader[object]:
        sampler = MixedBatchSampler.for_sources(
            self, batch_size, train, seed, self.cumulative_sizes
        )
        if train:
            return MixedTrainLoader.for_training(self, sampler, num_workers, generator)
        return DataLoader(
            self,
            batch_size=None,
            sampler=sampler,
            num_workers=num_workers,
            generator=generator,
        )


class MixedImageClassification(JointImageClassificationWithSVHN):
    """Five shared source scores followed by 100 shared local-class scores."""

    _checkpoint_fields = JointImageClassificationWithSVHN._checkpoint_fields | {
        "source_names"
    }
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
    def selected_sources(
        cls, source_names: tuple[str, ...] | None
    ) -> dict[str, type[ImageSource]]:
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

    def state_dict(self) -> dict[str, object]:
        return {**super().state_dict(), "source_names": tuple(self.sources)}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        if state_dict:
            if "source_names" not in state_dict:
                raise ValueError("Mixed image checkpoint sources require source_names.")
            saved_sources = state_dict["source_names"]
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
                image = _pad(image)
            elif image.size != (32, 32):
                image = _resize(image)
            image = _to_tensor(image)
        return _normalize(image)

    @property
    def _source_transform(self) -> SourceTransform:
        return self.preprocess_image

    def _batches(
        self, splits: Mapping[str, ImageSplit], *, train: bool
    ) -> _MixedImages:
        return _MixedImages(splits, tuple(self.sources))


class MixedImageClassificationExtended(MixedImageClassification):
    """Seven labeled image sources with the original five source IDs preserved."""

    sources = {
        **MixedImageClassification.sources,
        "image-net32": ImageNet32,
        "stl10": STL10,
    }
    test_sources = (*MixedImageClassification.test_sources, "stl10")
    num_classes = len(sources) + max(source.num_classes for source in sources.values())


class MixedImagePretrainingExtended(MixedImageClassificationExtended):
    """The extended image mix with STL-10's official unlabeled split."""

    sources = {**MixedImageClassificationExtended.sources, "stl10": STL10Unlabeled}
    test_sources = ()
    _checkpoint_fields = MixedImageClassificationExtended._checkpoint_fields | {
        "labeled_only"
    }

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

    @staticmethod
    def class_targets(source_ids: Tensor, local_class_ids: Tensor) -> Tensor:
        """Map native dense source IDs to disjoint class ranges, with -1 for STL-10."""
        if (
            source_ids.ndim != 1
            or source_ids.shape != local_class_ids.shape
            or source_ids.device != local_class_ids.device
            or source_ids.dtype != torch.long
            or local_class_ids.dtype != torch.long
        ):
            raise ValueError(
                "Mixed image source and local class IDs must be matching int64 vectors "
                "on the same device."
            )
        if ((source_ids < 0) | (source_ids >= len(CLASS_COUNTS))).any():
            raise ValueError(
                "Mixed image source IDs are outside the canonical source tuple."
            )

        class_counts = local_class_ids.new_tensor(CLASS_COUNTS)[source_ids]
        unlabeled = class_counts == 0
        invalid_labels = torch.where(
            unlabeled,
            local_class_ids != -1,
            (local_class_ids < 0) | (local_class_ids >= class_counts),
        )
        if invalid_labels.any():
            raise ValueError(
                "Mixed image local class IDs are invalid for their sources."
            )

        class_offsets = local_class_ids.new_tensor(CLASS_OFFSETS)[source_ids]
        return torch.where(unlabeled, -1, local_class_ids + class_offsets)

    def _batches(
        self, splits: Mapping[str, ImageSplit], *, train: bool
    ) -> _MixedImages:
        if train and self.labeled_only:
            # Keep the native validation splits and canonical dense source IDs.
            splits = {name: rows for name, rows in splits.items() if name != "stl10"}
        return super()._batches(splits, train=train)

    def state_dict(self) -> dict[str, object]:
        state = super().state_dict()
        if self.labeled_only:
            state["labeled_only"] = True
        return state

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        if (
            state_dict
            and state_dict.get("labeled_only", False) is not self.labeled_only
        ):
            raise ValueError("Mixed image checkpoint labeled-only fit setting differs.")
        super().load_state_dict(state_dict)
