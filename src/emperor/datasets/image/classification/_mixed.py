"""Sample-level mixing for image-only source and local-class prediction."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import islice, pairwise, zip_longest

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

from ._joint import JointImageClassificationWithSVHN, _GlobalBatchSampler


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
    def __init__(self, splits: dict[str, Dataset]):
        super().__init__(
            _TaggedImages(split, dataset_id)
            for dataset_id, split in enumerate(splits.values())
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

    _split_type = _MixedImages
    _sampler_type = _MixedBatchSampler
    _train_loader_type = _MixedTrainLoader
    num_classes = (
        len(JointImageClassificationWithSVHN.sources)
        + JointImageClassificationWithSVHN.num_classes
    )

    @staticmethod
    def preprocess_image(image: Image.Image) -> Tensor:
        """Convert a raw image to 3×32×32 using the same fixed scale for all sources."""
        image = image.convert("RGB")
        if image.size == (28, 28):
            image = TF.pad(image, 2, fill=0)
        elif image.size != (32, 32):
            image = TF.resize(image, [32, 32])
        return TF.normalize(TF.to_tensor(image), mean=(0.5,) * 3, std=(0.5,) * 3)

    def _source(self, source_type, seed):
        return super()._source(source_type, seed, image_transform=self.preprocess_image)
