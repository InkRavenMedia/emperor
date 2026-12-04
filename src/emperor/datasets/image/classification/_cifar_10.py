import torch
import torch.utils
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.transforms.transforms import Compose

from emperor.datasets._base import DataModule


class Cifar10(DataModule):
    default_width: int = 32
    default_height: int = 32
    num_classes: int = 10
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels

    def __init__(
        self,
        batch_size=64,
        resize: tuple = (32, 32),
        seed: int | None = None,
        *,
        image_transform=None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize
        self.image_transform = image_transform
        self.seed = None if seed is None else int(seed)
        if isinstance(resize, int):
            self.default_height = self.default_width = resize
        else:
            self.default_height, self.default_width = resize
        self.flattened_input_dim = (
            self.default_height * self.default_width * self.num_channels
        )
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim,
            num_classes=self.num_classes,
        )

    def prepare_data(self) -> None:
        datasets.CIFAR10(root=self.root, train=True, download=True)
        datasets.CIFAR10(root=self.root, train=False, download=True)

    val_split: float = 0.1

    def _setup_fit(self) -> None:
        full_train = datasets.CIFAR10(
            root=self.root,
            train=True,
            transform=self.image_transform or self.__get_train_transforms(),
        )
        val_size = int(len(full_train) * self.val_split)
        train_size = len(full_train) - val_size
        self.train, self.val = torch.utils.data.random_split(
            full_train,
            [train_size, val_size],
            generator=(
                torch.Generator().manual_seed(self.seed)
                if self.seed is not None
                else None
            ),
        )

    def _setup_validate(self) -> None:
        full_train = datasets.CIFAR10(
            root=self.root,
            train=True,
            transform=self.image_transform or self.__get_test_transforms(),
        )
        val_size = int(len(full_train) * self.val_split)
        train_size = len(full_train) - val_size
        _, self.val = torch.utils.data.random_split(
            full_train,
            [train_size, val_size],
            generator=(
                torch.Generator().manual_seed(self.seed)
                if self.seed is not None
                else None
            ),
        )

    def _setup_test(self) -> None:
        self.test = datasets.CIFAR10(
            root=self.root,
            train=False,
            transform=self.image_transform or self.__get_test_transforms(),
        )

    def __get_train_transforms(self) -> Compose:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __get_test_transforms(self) -> Compose:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        return transforms.Compose(
            [
                transforms.Resize(self.resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def _text_labels(self, indices) -> list:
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

    def get_dataloader(self, train: bool):
        data = self.train if train else self.val
        return torch.utils.data.DataLoader(
            data,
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

    def _get_test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
        )
