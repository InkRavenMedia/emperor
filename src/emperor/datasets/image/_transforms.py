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
        pass

    @abstractmethod
    def Resize(self, size: ImageSize) -> Callable[[Image.Image], Image.Image]:
        pass

    @abstractmethod
    def Pad(self, padding: int) -> Callable[[Image.Image], Image.Image]:
        pass

    @abstractmethod
    def RandomHorizontalFlip(self) -> Callable[[Image.Image], Image.Image]:
        pass

    @abstractmethod
    def ToTensor(self) -> ImageTransform:
        pass

    @abstractmethod
    def Normalize(
        self, mean: Sequence[float], std: Sequence[float]
    ) -> Callable[[Tensor], Tensor]:
        pass


transforms = cast(_Transforms, import_module("torchvision.transforms"))


class ImageNetNormalization:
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
