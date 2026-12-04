import torch
import torch.utils
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.transforms.transforms import Compose

from emperor.datasets._base import DataModule


class SVHN(DataModule):
    default_width: int = 32
    default_height: int = 32
    num_classes: int = 10
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels

    def __init__(
        self,
        batch_size,
        resize=(32, 32),
        *,
        image_transform=None,
    ):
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

    def _dataset(self, split: str):
        return datasets.SVHN(
            root=self.root,
            split=split,
            transform=self.image_transform or self._transforms(),
        )

    def _transforms(self) -> Compose:
        mean = (0.4377, 0.4438, 0.4728)
        std = (0.1980, 0.2010, 0.1970)
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def _text_labels(self, indices):
        return [str(int(i)) for i in indices]

    def get_dataloader(self, train: bool):
        data = self.train if train else self.val
        return torch.utils.data.DataLoader(
            data,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            drop_last=True,
        )


class _JointSVHN(SVHN):
    def __init__(
        self, batch_size: int, seed: int | None = None, *, image_transform=None
    ) -> None:
        super().__init__(batch_size, image_transform=image_transform)
        self.seed = seed

    def prepare_data(self) -> None:
        super().prepare_data()
        datasets.SVHN(root=self.root, split="extra", download=True)

    def _split_training_data(self):
        dataset = self._dataset("train")
        validation_size = len(dataset) // 10
        return torch.utils.data.random_split(
            dataset,
            (len(dataset) - validation_size, validation_size),
            generator=(
                torch.Generator().manual_seed(self.seed)
                if self.seed is not None
                else None
            ),
        )

    def _setup_fit(self) -> None:
        standard_training, self.val = self._split_training_data()
        self.train = torch.utils.data.ConcatDataset(
            (standard_training, self._dataset("extra"))
        )

    def _setup_validate(self) -> None:
        _, self.val = self._split_training_data()

    def _setup_test(self) -> None:
        self.test = self._dataset("test")

    def _get_test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test, batch_size=self.batch_size, num_workers=self.num_workers
        )
