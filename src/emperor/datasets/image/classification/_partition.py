"""Partition a classification source once, separately from its image transforms."""

from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from emperor.datasets._base import DataModule
from emperor.datasets._loading import standard_loader
from emperor.datasets.image._transforms import ImageSize, ImageTransform, transforms

ImageSample = tuple[Tensor, int]


class _IndexVector(Protocol):
    @abstractmethod
    def tolist(self) -> list[int]:
        """Return the indices as Python integers."""


def random_indices(size: int, generator: torch.Generator | None) -> list[int]:
    # randperm always returns a one-dimensional int64 tensor.
    return cast(_IndexVector, torch.randperm(size, generator=generator)).tolist()


class ImageDataset(Dataset[ImageSample]):
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of images in the split."""


class ClassificationSource(Protocol):
    @abstractmethod
    def __call__(
        self,
        *,
        root: str,
        train: bool,
        transform: ImageTransform | None = None,
        download: bool = False,
    ) -> ImageDataset:
        """Open the requested training or evaluation source."""


class SplitSource(Protocol):
    @abstractmethod
    def __call__(
        self,
        *,
        root: str,
        split: str,
        transform: ImageTransform | None = None,
        download: bool = False,
    ) -> ImageDataset:
        """Open the requested training or evaluation source."""


class _ImageSources(Protocol):
    MNIST: ClassificationSource
    FashionMNIST: ClassificationSource
    CIFAR10: ClassificationSource
    CIFAR100: ClassificationSource
    SVHN: SplitSource
    STL10: SplitSource


datasets = cast(_ImageSources, import_module("torchvision.datasets"))


@dataclass(frozen=True)
class _Partition:
    root: Path
    size: int
    val_split: float
    min_validation: int
    seed: int | None
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]


class SingleSourceClassification(DataModule):
    """Build ordinary image loaders and keep a holdout stable across setup stages."""

    _partition: _Partition | None = None
    seed: int | None = None
    val: Subset[ImageSample] | ImageDataset
    test: ImageDataset
    train: Subset[ImageSample] | ImageDataset | ConcatDataset[ImageSample]

    def _partition_for(
        self, size: int, val_split: float, seed: int | None, *, min_validation: int = 0
    ) -> _Partition:
        previous = self._partition
        root = Path(self.root).resolve()
        if previous is not None and (
            previous.root == root
            and previous.size == size
            and previous.seed == seed
            and previous.val_split == val_split
            and previous.min_validation == min_validation
        ):
            return previous

        # Match random_split's single permutation and its integer split lengths.
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        order = random_indices(size, generator)
        train_size = size - max(min_validation, int(size * val_split))
        split = _Partition(
            root,
            size,
            val_split,
            min_validation,
            seed,
            tuple(order[:train_size]),
            tuple(order[train_size:]),
        )
        self._partition = split
        if hasattr(self, "train"):
            del self.train
        return split

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return standard_loader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=train,
            seed=self.seed,
        )

    def _get_test_dataloader(self) -> DataLoader[object]:
        return standard_loader(
            self.test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=False,
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        return [str(int(index)) for index in indices]


class PartitionedClassification(SingleSourceClassification):
    """Hold validation rows out of one training source for the lifetime of a split."""

    default_height: int
    default_width: int
    flattened_input_dim: int
    num_channels: int
    num_classes: int
    val_split: float
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __init__(
        self,
        batch_size: int,
        resize: ImageSize,
        seed: int | None,
        *,
        padding: int = 0,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__()
        if padding < 0:
            raise ValueError("Image padding must be nonnegative.")
        self.batch_size = batch_size
        self.resize = resize
        self.image_transform = image_transform
        self.padding = padding
        self.seed = None if seed is None else int(seed)
        height, width = (resize, resize) if isinstance(resize, int) else resize
        self.default_height = height + 2 * padding
        self.default_width = width + 2 * padding
        self.flattened_input_dim = (
            self.default_height * self.default_width * self.num_channels
        )
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim, num_classes=self.num_classes
        )

    @property
    @abstractmethod
    def _source(self) -> ClassificationSource:
        """Resolve the source factory when the split is opened."""

    def prepare_data(self) -> None:
        for train in (True, False):
            self._source(root=self.root, train=train, download=True)

    def _setup_fit(self) -> None:
        training = self._source(
            root=self.root, train=True, transform=self._training_transform()
        )
        validation = self._validation_view(training)
        if len(training) != len(validation):
            raise ValueError("Training and validation views must have the same length.")
        split = self._partition_for(len(training), self.val_split, self.seed)
        self.train = Subset(training, split.train_indices)
        self.val = Subset(validation, split.val_indices)

    def _setup_validate(self) -> None:
        validation = self._source(
            root=self.root, train=True, transform=self._evaluation_transform()
        )
        split = self._partition_for(len(validation), self.val_split, self.seed)
        self.val = Subset(validation, split.val_indices)

    def _setup_test(self) -> None:
        self.test = self._source(
            root=self.root, train=False, transform=self._evaluation_transform()
        )

    def _training_transform(self) -> ImageTransform:
        return self._evaluation_transform()

    def _evaluation_transform(self) -> ImageTransform:
        if self.image_transform is not None:
            return self.image_transform
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                *([transforms.Pad(self.padding)] if self.padding else []),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ]
        )

    def _validation_view(self, training: ImageDataset) -> ImageDataset:
        return training
