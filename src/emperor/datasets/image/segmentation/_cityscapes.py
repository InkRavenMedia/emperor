import torch

from emperor.datasets.image._spatial import SpatialDataModule, datasets
from emperor.datasets.image._transforms import ImageNetNormalization

from ._geometry import Segmentation, SegmentationDataset, SegmentationGeometry

_LABELS = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)


class _SegmentationDataset(SegmentationDataset):
    @staticmethod
    def build_train_id_lookup() -> torch.Tensor:
        lookup = torch.full((256,), 255, dtype=torch.long)
        for category in datasets.Cityscapes.classes:
            if 0 <= category.id < len(lookup) and 0 <= category.train_id < len(_LABELS):
                lookup[category.id] = category.train_id
        return lookup

    def __getitem__(self, index: int) -> Segmentation:
        image, mask = super().__getitem__(index)
        return image, _TRAIN_ID_LOOKUP[mask]


_TRAIN_ID_LOOKUP = _SegmentationDataset.build_train_id_lookup()


class Cityscapes(SpatialDataModule[Segmentation]):
    default_width: int = 512
    default_height: int = 256
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    num_classes: int = 19  # 19 training classes (ignoring void/unlabelled)

    labels = _LABELS

    def __init__(
        self,
        batch_size: int = 8,
        resize: tuple[int, int] = (256, 512),
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize

    def _dataset(self, train: bool) -> _SegmentationDataset:
        source = datasets.Cityscapes(
            root=self.root,
            split="train" if train else "val",
            mode="fine",
            target_type="semantic",
        )
        return _SegmentationDataset(
            source, SegmentationGeometry(ImageNetNormalization.resized(self.resize))
        )
