from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from emperor.datasets._base import DataModule


class _STL10DataModule(DataModule):
    default_width = 32
    default_height = 32
    num_classes = 10
    num_channels = 3
    flattened_input_dim = default_width * default_height * num_channels

    _fit_split: str

    def __init__(
        self,
        batch_size: int = 64,
        seed: int | None = None,
        *,
        root: str | Path = "data",
        num_workers: int = 4,
        image_transform=None,
    ) -> None:
        super().__init__(root=root, num_workers=num_workers)
        self.batch_size = batch_size
        self.seed = None if seed is None else int(seed)
        self._transform = image_transform or transforms.Compose(
            [
                transforms.Resize((self.default_height, self.default_width)),
                transforms.ToTensor(),
            ]
        )
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim,
            num_classes=self.num_classes,
        )

    def prepare_data(self) -> None:
        datasets.STL10(root=self.root, split=self._fit_split, download=True)

    def _dataset(self, split: str) -> datasets.STL10:
        return datasets.STL10(root=self.root, split=split, transform=self._transform)

    def _split_for_fit(self):
        source = self._dataset(self._fit_split)
        if len(source) < 2:
            raise ValueError(f"STL-10 {self._fit_split} requires at least two images.")
        validation_size = max(1, len(source) // 10)
        return random_split(
            source,
            (len(source) - validation_size, validation_size),
            generator=torch.Generator().manual_seed(
                0 if self.seed is None else self.seed
            ),
        )

    def _setup_fit(self) -> None:
        self.train, self.val = self._split_for_fit()

    def _setup_validate(self) -> None:
        _, self.val = self._split_for_fit()

    def get_dataloader(self, train: bool) -> DataLoader:
        return DataLoader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            drop_last=train,
            generator=(
                torch.Generator().manual_seed(self.seed)
                if train and self.seed is not None
                else None
            ),
        )

    def _text_labels(self, indices) -> list[str]:
        return [str(int(index)) for index in indices]


class STL10(_STL10DataModule):
    """Labeled STL-10 with validation held out of training and an official test split."""

    _fit_split = "train"

    def _setup_test(self) -> None:
        self.test = self._dataset("test")

    def _get_test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test, batch_size=self.batch_size, num_workers=self.num_workers
        )


class STL10Unlabeled(_STL10DataModule):
    """The official STL-10 unlabeled split for masked pixel reconstruction."""

    _fit_split = "unlabeled"
