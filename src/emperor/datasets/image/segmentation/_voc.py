from emperor.datasets.image._spatial import VOC_LABELS, SpatialDataModule, datasets
from emperor.datasets.image._transforms import normalized_image_transform

from ._geometry import Segmentation, SegmentationDataset, SegmentationGeometry


class VOCSegmentation(SpatialDataModule[Segmentation]):
    default_width: int = 256
    default_height: int = 256
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    num_classes: int = 21  # 20 object classes + background

    labels = VOC_LABELS

    def __init__(
        self,
        batch_size: int = 16,
        resize: tuple[int, int] = (256, 256),
        year: str = "2012",
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize
        self.year = year

    def prepare_data(self) -> None:
        for split in ("train", "val"):
            datasets.VOCSegmentation(
                root=self.root, year=self.year, image_set=split, download=True
            )

    def _dataset(self, train: bool) -> SegmentationDataset:
        source = datasets.VOCSegmentation(
            root=self.root, year=self.year, image_set="train" if train else "val"
        )
        return SegmentationDataset(
            source, SegmentationGeometry(normalized_image_transform(self.resize))
        )
