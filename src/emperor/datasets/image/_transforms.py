"""Image transforms shared by adapters with the same pixel convention."""

from abc import abstractmethod
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, cast

from PIL import Image
from torch import Tensor

ImageTransform = Callable[[Image.Image], Tensor]
ImageSize = int | tuple[int, int]


class _Transforms(Protocol):
    @abstractmethod
    def Compose(self, transforms: Sequence[object]) -> ImageTransform:
        """Run image operations in sequence."""

    @abstractmethod
    def Resize(self, size: ImageSize) -> Callable[[Image.Image], Image.Image]:
        """Create the requested image resize operation."""

    @abstractmethod
    def Pad(self, padding: int) -> Callable[[Image.Image], Image.Image]:
        """Pad each side with the specified number of pixels."""

    @abstractmethod
    def RandomHorizontalFlip(self) -> Callable[[Image.Image], Image.Image]:
        """Flip an image horizontally with probability 0.5."""

    @abstractmethod
    def ToTensor(self) -> ImageTransform:
        """Convert image pixels to a channel-first tensor."""

    @abstractmethod
    def Normalize(
        self, mean: Sequence[float], std: Sequence[float]
    ) -> Callable[[Tensor], Tensor]:
        """Create a channel-wise normalization transform."""


# Torchvision does not publish typing metadata for its transform factories.
transforms = cast(_Transforms, import_module("torchvision.transforms"))


class ImageNetNormalization:
    """Resize and normalize an RGB image with the ImageNet channel statistics."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    @classmethod
    def resized(cls, resize: tuple[int, int]) -> ImageTransform:
        return transforms.Compose(
            [
                transforms.Resize(resize),
                transforms.ToTensor(),
                transforms.Normalize(cls.MEAN, cls.STD),
            ]
        )
