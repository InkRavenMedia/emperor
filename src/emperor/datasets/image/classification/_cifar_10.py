from collections.abc import Iterable

from torch import Tensor

from emperor.datasets.image._transforms import ImageSize, ImageTransform

from ._partition import (
    ClassificationSource,
    PartitionedClassification,
    datasets,
)


class Cifar10(PartitionedClassification):
    default_width: int = 32
    default_height: int = 32
    num_classes: int = 10
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    val_split: float = 0.1
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.247, 0.2435, 0.2616)

    def __init__(
        self,
        batch_size: int = 64,
        resize: ImageSize = (32, 32),
        seed: int | None = None,
        *,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__(batch_size, resize, seed, image_transform=image_transform)

    @property
    def _source(self) -> ClassificationSource:
        return datasets.CIFAR10

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        labels = [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ]
        return [labels[int(i)] for i in indices]
