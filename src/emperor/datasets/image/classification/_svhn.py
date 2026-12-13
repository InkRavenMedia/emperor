from torch.utils.data import ConcatDataset, Subset

from emperor.datasets.image._transforms import ImageSize, ImageTransform, transforms

from ._partition import ImageDataset, ImageSample, SingleSourceClassification, datasets


class SVHN(SingleSourceClassification):
    default_width: int = 32
    default_height: int = 32
    num_classes: int = 10
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels

    def __init__(
        self,
        batch_size: int,
        resize: ImageSize = (32, 32),
        *,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize
        self.image_transform = image_transform

    def prepare_data(self) -> None:
        datasets.SVHN(root=self.root, split="train", download=True)
        datasets.SVHN(root=self.root, split="test", download=True)

    def _setup_fit(self) -> None:
        self.train = self._dataset("train")
        self._setup_validate()

    def _setup_validate(self) -> None:
        self.val = self._dataset("test")

    def _dataset(self, split: str) -> ImageDataset:
        return datasets.SVHN(
            root=self.root,
            split=split,
            transform=self._transforms()
            if self.image_transform is None
            else self.image_transform,
        )

    def _transforms(self) -> ImageTransform:
        mean = (0.4377, 0.4438, 0.4728)
        std = (0.1980, 0.2010, 0.1970)
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )


class JointSVHN(SVHN):
    def __init__(
        self,
        batch_size: int,
        seed: int | None = None,
        *,
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__(batch_size, image_transform=image_transform)
        self.seed = seed

    def prepare_data(self) -> None:
        super().prepare_data()
        datasets.SVHN(root=self.root, split="extra", download=True)

    def _split_training_data(self) -> tuple[Subset[ImageSample], Subset[ImageSample]]:
        dataset = self._dataset("train")
        split = self._partition_for(len(dataset), 0.1, self.seed)
        return Subset(dataset, split.train_indices), Subset(dataset, split.val_indices)

    def _setup_fit(self) -> None:
        standard_training, self.val = self._split_training_data()
        self.train = ConcatDataset((standard_training, self._dataset("extra")))

    def _setup_validate(self) -> None:
        _, self.val = self._split_training_data()

    def _setup_test(self) -> None:
        self.test = self._dataset("test")
