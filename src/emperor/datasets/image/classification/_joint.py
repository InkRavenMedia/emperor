"""Full-pass, single-source batches for joint ViT image classification."""

from __future__ import annotations

import random
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping
from typing import NamedTuple, Protocol

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule

from ._cifar_10 import Cifar10
from ._cifar_100 import Cifar100
from ._fashion_mnist import FashionMNIST
from ._imagenet32 import ImageNet32
from ._mnist import Mnist
from ._partition import ImageSample
from ._sampling import JointBatchSampler, JointDraw
from ._stl10 import STL10, STL10Unlabeled
from ._svhn import JointSVHN

ImageSource = (
    Mnist
    | FashionMNIST
    | Cifar10
    | Cifar100
    | JointSVHN
    | ImageNet32
    | STL10
    | STL10Unlabeled
)
SourceTransform = Callable[[Image.Image | Tensor], Tensor]


class ImageSplit(Protocol):
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of images in the split."""

    @abstractmethod
    def __getitem__(self, index: int, /) -> ImageSample:
        """Read one image and its matching annotations."""


class ImageBatches(Protocol):
    @abstractmethod
    def loader(
        self,
        batch_size: int,
        train: bool,
        seed: int,
        num_workers: int,
        generator: torch.Generator | None,
    ) -> DataLoader[object]:
        """Create the sampler and loader for this source layout."""


class JointImageBatch(NamedTuple):
    images: Tensor
    labels: Tensor
    dataset_id: str


class _SourceBatches(Dataset[JointImageBatch]):
    """Each sampler key asks a single worker to load one homogeneous batch."""

    def __init__(self, splits: Mapping[str, ImageSplit]) -> None:
        self.splits = splits
        self.sizes = {name: len(split) for name, split in splits.items()}

    def __len__(self) -> int:
        return sum(self.sizes.values())

    def __getitem__(self, key: JointDraw) -> JointImageBatch:
        name, indices = key
        if not indices:
            # A distributed peer can have no examples in the global tail.
            return JointImageBatch(
                torch.empty(0, 3, 32, 32), torch.empty(0, dtype=torch.long), name
            )
        images, labels = zip(
            *(self.splits[name][index] for index in indices), strict=True
        )
        batch = torch.stack(images)
        if batch.shape[1] == 1:
            batch = batch.expand(-1, 3, -1, -1)
        return JointImageBatch(batch, torch.tensor(labels, dtype=torch.long), name)

    def loader(
        self,
        batch_size: int,
        train: bool,
        seed: int,
        num_workers: int,
        generator: torch.Generator | None,
    ) -> DataLoader[object]:
        return DataLoader(
            self,
            batch_size=None,
            sampler=JointBatchSampler.for_sources(
                self, batch_size, train, seed, self.sizes
            ),
            num_workers=num_workers,
            generator=generator,
        )


class JointImageClassification(DataModule):
    """Four-source classification with one source per global batch."""

    sources: dict[str, type[ImageSource]] = {
        "mnist": Mnist,
        "fashion-mnist": FashionMNIST,
        "cifar10": Cifar10,
        "cifar100": Cifar100,
    }
    default_height = default_width = 32
    num_channels = 3
    flattened_input_dim = num_channels * default_height * default_width
    # Upper bound for the package's scalar output-dimension metadata.
    num_classes = max(source.num_classes for source in sources.values())
    test_sources: tuple[str, ...] = tuple(sources)
    _checkpoint_fields = frozenset({"run_seed"})

    def __init__(self, batch_size: int, seed: int | None = None) -> None:
        super().__init__()
        if batch_size <= 0:
            raise ValueError(
                "Joint image classification requires a positive batch size."
            )
        self.batch_size = batch_size
        self.seed = seed
        self._run_seed: int | None = None
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim, num_classes=self.num_classes
        )

    @property
    def _source_transform(self) -> SourceTransform | None:
        return None

    def _source(self, source_type: type[ImageSource], seed: int | None) -> ImageSource:
        if issubclass(source_type, (Mnist, FashionMNIST)):
            source = source_type(
                batch_size=self.batch_size,
                seed=seed,
                padding=2,
                image_transform=self._source_transform,
            )
        else:
            source = source_type(
                batch_size=self.batch_size,
                seed=seed,
                image_transform=self._source_transform,
            )
        source.root = self.root
        return source

    def prepare_data(self) -> None:
        for source_type in self.sources.values():
            self._source(source_type, self.seed).prepare_data()

    def _seed_for_run(self) -> int:
        if self._run_seed is None:
            seed = self.seed if self.seed is not None else random.randrange(2**63)
            if torch.distributed.is_initialized():
                values = [seed]
                torch.distributed.broadcast_object_list(values, src=0)
                seed = values[0]
            self._run_seed = seed
        return self._run_seed

    def state_dict(self) -> dict[str, object]:
        return {"run_seed": self._run_seed} if self._run_seed is not None else {}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        if not state_dict.keys() <= self._checkpoint_fields:
            raise ValueError("Unexpected image checkpoint fields.")
        if "run_seed" not in state_dict:
            return
        seed = state_dict["run_seed"]
        if type(seed) is not int or not -(2**63) <= seed < 2**64:
            raise ValueError(
                "An image checkpoint run_seed must be a valid integer seed."
            )
        if seed == self._run_seed:
            return
        self._run_seed = seed
        # Lightning sets up the splits before restoring data-module state.
        if hasattr(self, "train"):
            self._setup_fit()
        elif hasattr(self, "val"):
            self._setup_validate()

    def _sources_for(self, stage: str) -> Iterator[tuple[str, ImageSource]]:
        names = self.test_sources if stage == "test" else tuple(self.sources)
        for name in names:
            source = self._source(self.sources[name], self._seed_for_run())
            source.setup(stage)
            yield name, source

    def _batches(
        self, splits: Mapping[str, ImageSplit], *, train: bool
    ) -> ImageBatches:
        return _SourceBatches(splits)

    def _setup_fit(self) -> None:
        training: dict[str, ImageSplit] = {}
        validation: dict[str, ImageSplit] = {}
        for name, source in self._sources_for("fit"):
            training[name] = source.train
            validation[name] = source.val
        self.train = self._batches(training, train=True)
        self.val = self._batches(validation, train=False)

    def _setup_validate(self) -> None:
        splits = {name: source.val for name, source in self._sources_for("validate")}
        self.val = self._batches(splits, train=False)

    def _setup_test(self) -> None:
        # Only sources with an official test split are opened for this stage.
        splits = {
            name: source.test
            for name, source in self._sources_for("test")
            if not isinstance(source, ImageNet32)
        }
        self.test = self._batches(splits, train=False)

    def _loader(self, split: ImageBatches, train: bool) -> DataLoader[object]:
        generator = (
            torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        )
        return split.loader(
            self.batch_size, train, self._seed_for_run(), self.num_workers, generator
        )

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self._loader(self.train if train else self.val, train)

    def _get_test_dataloader(self) -> DataLoader[object]:
        return self._loader(self.test, False)


class JointImageClassificationWithSVHN(JointImageClassification):
    """Five-source joint classification with extra SVHN training images."""

    sources = {**JointImageClassification.sources, "svhn": JointSVHN}
    test_sources = tuple(sources)
