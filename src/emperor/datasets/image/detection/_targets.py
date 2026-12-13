"""Detection batches keep one target per image, including images with no boxes."""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from emperor.datasets.image._spatial import SpatialDataModule

Target = dict[str, Tensor]
Detection = tuple[Tensor, Target]


class DetectionDataModule(SpatialDataModule[Detection]):
    @staticmethod
    def target(boxes: list[list[float]], labels: list[int]) -> Target:
        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    @staticmethod
    def collate(batch: Sequence[Detection]) -> tuple[list[Tensor], list[Target]]:
        images, targets = zip(*batch, strict=True)
        return list(images), list(targets)

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return DataLoader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            drop_last=train,
            collate_fn=self.collate,
        )
