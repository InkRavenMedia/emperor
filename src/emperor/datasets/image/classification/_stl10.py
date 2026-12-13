from pathlib import Path

from torch.utils.data import Subset

from emperor.datasets.image._transforms import ImageTransform, transforms

from ._partition import ImageDataset, ImageSample, SingleSourceClassification, datasets


class _STL10DataModule(SingleSourceClassification):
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
        image_transform: ImageTransform | None = None,
    ) -> None:
        super().__init__(root=str(root), num_workers=num_workers)
        self.batch_size = batch_size
        self.seed = None if seed is None else int(seed)
        self._transform = (
            image_transform
            if image_transform is not None
            else transforms.Compose(
                [
                    transforms.Resize((self.default_height, self.default_width)),
                    transforms.ToTensor(),
                ]
            )
        )
        self._resolve_metadata(
            flattened_input_dim=self.flattened_input_dim,
            num_classes=self.num_classes,
        )

    def prepare_data(self) -> None:
        datasets.STL10(root=self.root, split=self._fit_split, download=True)

    def _dataset(self, split: str) -> ImageDataset:
        return datasets.STL10(root=self.root, split=split, transform=self._transform)

    def _split_for_fit(self) -> tuple[Subset[ImageSample], Subset[ImageSample]]:
        source = self._dataset(self._fit_split)
        if len(source) < 2:
            raise ValueError(f"STL-10 {self._fit_split} requires at least two images.")
        seed = 0 if self.seed is None else self.seed
        split = self._partition_for(len(source), 0.1, seed, min_validation=1)
        return Subset(source, split.train_indices), Subset(source, split.val_indices)

    def _setup_fit(self) -> None:
        self.train, self.val = self._split_for_fit()

    def _setup_validate(self) -> None:
        _, self.val = self._split_for_fit()


class STL10(_STL10DataModule):
    """Labeled STL-10 with validation held out of training and an official test split."""

    _fit_split = "train"

    def _setup_test(self) -> None:
        self.test = self._dataset("test")


class STL10Unlabeled(_STL10DataModule):
    """The official STL-10 unlabeled split for masked pixel reconstruction."""

    _fit_split = "unlabeled"
