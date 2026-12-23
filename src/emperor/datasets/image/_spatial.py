from abc import abstractmethod
from collections.abc import Iterable
from importlib import import_module
from typing import Generic, NotRequired, Protocol, TypedDict, TypeVar, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule

_Sample = TypeVar("_Sample")
_Target = TypeVar("_Target", covariant=True)


class PairedImages(Protocol[_Target]):
    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[Image.Image, _Target]:
        pass


class CocoAnnotation(TypedDict):
    category_id: int
    bbox: NotRequired[tuple[float, float, float, float]]
    segmentation: NotRequired[object]


class _CocoAPI(Protocol):
    @abstractmethod
    def getCatIds(self) -> list[int]:
        pass

    @abstractmethod
    def annToMask(self, annotation: CocoAnnotation) -> NDArray[np.uint8]:
        pass


class CocoSource(PairedImages[list[CocoAnnotation]], Protocol):
    coco: _CocoAPI


class _VOCObject(TypedDict):
    name: str
    bndbox: dict[str, str]


class VOCAnnotation(TypedDict):
    size: dict[str, str]
    object: NotRequired[_VOCObject | list[_VOCObject]]


class VOCRecord(TypedDict):
    annotation: VOCAnnotation


class _CityClass(Protocol):
    id: int
    train_id: int


class _Cityscapes(Protocol):
    classes: list[_CityClass]

    @abstractmethod
    def __call__(
        self, *, root: str, split: str, mode: str, target_type: str
    ) -> PairedImages[Image.Image]:
        pass


class _SpatialSources(Protocol):
    Cityscapes: _Cityscapes

    @abstractmethod
    def CocoDetection(self, *, root: str, annFile: str) -> CocoSource:
        pass

    @abstractmethod
    def VOCDetection(
        self, *, root: str, year: str, image_set: str, download: bool = False
    ) -> PairedImages[VOCRecord]:
        pass

    @abstractmethod
    def VOCSegmentation(
        self, *, root: str, year: str, image_set: str, download: bool = False
    ) -> PairedImages[Image.Image]:
        pass


datasets = cast(_SpatialSources, import_module("torchvision.datasets"))


class SpatialDataModule(DataModule, Generic[_Sample]):
    labels: tuple[str, ...]
    resize: tuple[int, int]

    @staticmethod
    def coco_label_ids(source: CocoSource) -> dict[int, int]:
        return {
            category: index
            for index, category in enumerate(sorted(source.coco.getCatIds()), start=1)
        }

    @abstractmethod
    def _dataset(self, train: bool) -> Dataset[_Sample]:
        pass

    def _setup_fit(self) -> None:
        self.train = self._dataset(train=True)
        self._setup_validate()

    def _setup_validate(self) -> None:
        self.val = self._dataset(train=False)

    def get_dataloader(self, train: bool) -> DataLoader[object]:
        return self.standard_loader(
            self.train if train else self.val,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | Tensor]) -> list[str]:
        return [self.labels[int(index)] for index in indices]


VOC_LABELS = (
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)


COCO_LABELS = (
    "background",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
