from collections.abc import Iterable

from torch import Tensor

from emperor.datasets.image._transforms import ImageSize, ImageTransform, transforms

from ._partition import (
    ClassificationSource,
    ImageDataset,
    PartitionedClassification,
    datasets,
)


class Cifar100(PartitionedClassification):
    default_width: int = 32
    default_height: int = 32
    num_classes: int = 100
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    val_split: float = 0.1
    mean = (0.5071, 0.4865, 0.4409)
    std = (0.2673, 0.2564, 0.2761)

    def __init__(
        self,
        batch_size: int,
        resize: ImageSize = (32, 32),
        seed: int | None = None,
        *,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__(batch_size, resize, seed, image_transform=image_transform)

    @property
    def _source(self) -> ClassificationSource:
        return datasets.CIFAR100

    def _training_transform(self) -> ImageTransform:
        if self.image_transform is not None:
            return self.image_transform
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ]
        )

    def _validation_view(self, training: ImageDataset) -> ImageDataset:
        # Keep the training-only flip out of the validation view.
        return self._source(
            root=self.root, train=True, transform=self._evaluation_transform()
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        labels = [
            "apple",
            "aquarium_fish",
            "baby",
            "bear",
            "beaver",
            "bed",
            "bee",
            "beetle",
            "bicycle",
            "bottle",
            "bowl",
            "boy",
            "bridge",
            "bus",
            "butterfly",
            "camel",
            "can",
            "castle",
            "caterpillar",
            "cattle",
            "chair",
            "chimpanzee",
            "clock",
            "cloud",
            "cockroach",
            "couch",
            "crab",
            "crocodile",
            "cup",
            "dinosaur",
            "dolphin",
            "elephant",
            "flatfish",
            "forest",
            "fox",
            "girl",
            "hamster",
            "house",
            "kangaroo",
            "keyboard",
            "lamp",
            "lawn_mower",
            "leopard",
            "lion",
            "lizard",
            "lobster",
            "man",
            "maple_tree",
            "motorcycle",
            "mountain",
            "mouse",
            "mushroom",
            "oak_tree",
            "orange",
            "orchid",
            "otter",
            "palm_tree",
            "pear",
            "pickup_truck",
            "pine_tree",
            "plain",
            "plate",
            "poppy",
            "porcupine",
            "possum",
            "rabbit",
            "raccoon",
            "ray",
            "road",
            "rocket",
            "rose",
            "sea",
            "seal",
            "shark",
            "shrew",
            "skunk",
            "skyscraper",
            "snail",
            "snake",
            "spider",
            "squirrel",
            "streetcar",
            "sunflower",
            "sweet_pepper",
            "table",
            "tank",
            "telephone",
            "television",
            "tiger",
            "tractor",
            "train",
            "trout",
            "tulip",
            "turtle",
            "wardrobe",
            "whale",
            "willow_tree",
            "wolf",
            "woman",
            "worm",
        ]
        return [labels[int(i)] for i in indices]
