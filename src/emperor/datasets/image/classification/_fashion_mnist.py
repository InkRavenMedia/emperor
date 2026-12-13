from collections.abc import Iterable

from torch import Tensor

from emperor.datasets.image._transforms import ImageSize, ImageTransform

from ._partition import (
    ClassificationSource,
    PartitionedClassification,
    datasets,
)


class FashionMNIST(PartitionedClassification):
    default_width: int = 28
    default_height: int = 28
    num_classes: int = 10
    num_channels: int = 1
    flattened_input_dim: int = default_width * default_height * num_channels
    val_split: float = 0.1
    mean = (0.286,)
    std = (0.353,)

    def __init__(
        self,
        batch_size: int,
        resize: ImageSize = (28, 28),
        seed: int | None = None,
        *,
        padding: int = 0,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__(
            batch_size, resize, seed, padding=padding, image_transform=image_transform
        )

    @property
    def _source(self) -> ClassificationSource:
        return datasets.FashionMNIST

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        labels = [
            "t-shirt",
            "trouser",
            "pullover",
            "dress",
            "coat",
            "sandal",
            "shirt",
            "sneaker",
            "bag",
            "ankle boot",
        ]
        return [labels[int(i)] for i in indices]
