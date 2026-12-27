import pickle
from collections.abc import Callable, Iterable
from math import prod
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets.image.classification._validation import ImageNet32Validator

_IMAGE_SHAPE = (3, 32, 32)
_FLATTENED_INPUT_DIM = prod(_IMAGE_SHAPE)
_NUM_CLASSES = 1000
_TRAIN_BATCHES = tuple(f"train_data_batch_{index}" for index in range(1, 11))
_VALIDATION_BATCH = "val_data"


class ImageNet32(DataModule):
    VALIDATOR = ImageNet32Validator

    num_channels, default_height, default_width = _IMAGE_SHAPE
    num_classes: int = _NUM_CLASSES
    flattened_input_dim: int = _FLATTENED_INPUT_DIM

    def __init__(
        self,
        batch_size: int = 64,
        seed: int | None = None,
        *,
        root: str | Path = "data",
        num_workers: int = 4,
        image_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__(root=str(root), num_workers=num_workers)
        self.batch_size = batch_size
        self.seed = None if seed is None else int(seed)
        self.image_transform = image_transform
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim,
            num_classes=self.num_classes,
        )

    def _setup_fit(self) -> None:
        *training_paths, validation_path = self._batch_paths(
            (*_TRAIN_BATCHES, _VALIDATION_BATCH)
        )
        validation = _ImageNet32Batch(validation_path, self.image_transform)
        self.train = ConcatDataset[tuple[torch.Tensor, int]](
            _ImageNet32Batch(path, self.image_transform) for path in training_paths
        )
        self.val = validation

    def _setup_validate(self) -> None:
        (path,) = self._batch_paths((_VALIDATION_BATCH,))
        self.val = _ImageNet32Batch(path, self.image_transform)

    def _batch_paths(self, filenames: tuple[str, ...]) -> tuple[Path, ...]:
        directory = Path(self.root) / "imagenet32"
        paths = tuple(directory / filename for filename in filenames)
        self.VALIDATOR.validate_batch_files(paths, directory)
        return paths

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self.standard_loader(
            self.train if train else self.val,
            train=train,
            seed=self.seed,
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        return [str(int(index)) for index in indices]


class _ImageNet32Batch(Dataset[tuple[torch.Tensor, int]]):
    VALIDATOR = ImageNet32Validator

    def __init__(
        self,
        path: Path,
        image_transform: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> None:
        with path.open("rb") as file:
            raw: object = pickle.load(file, encoding="latin1")
        self.VALIDATOR.validate_batch_fields(raw, path)

        batch = cast(dict[str, ArrayLike], raw)
        pixels = np.asarray(batch["data"])
        self.VALIDATOR.validate_pixel_array(pixels, path, _FLATTENED_INPUT_DIM)

        labels = np.asarray(batch["labels"])
        self.VALIDATOR.validate_class_labels(labels, len(pixels), path, _NUM_CLASSES)

        self.pixels = pixels.reshape(-1, *_IMAGE_SHAPE)
        self.labels = labels.astype(np.int64, copy=False) - 1
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = torch.as_tensor(self.pixels[index]).to(dtype=torch.float32).div_(255)
        if self.image_transform is not None:
            image = self.image_transform(image)
        return image, int(self.labels[index])
