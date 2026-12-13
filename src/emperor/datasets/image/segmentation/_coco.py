import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from emperor.datasets.image._spatial import (
    COCO_LABELS,
    CocoAnnotation,
    CocoSource,
    SpatialDataModule,
    coco_label_ids,
    datasets,
)
from emperor.datasets.image._transforms import normalized_image_transform

from ._geometry import Segmentation, SegmentationGeometry


class _SegmentationDataset(Dataset[Segmentation]):
    def __init__(self, dataset: CocoSource, geometry: SegmentationGeometry) -> None:
        self.dataset = dataset
        self.geometry = geometry
        self.cat_id_to_label = coco_label_ids(dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Segmentation:
        image, annotations = self.dataset[idx]
        source_width, source_height = image.size
        mask = self._build_mask(
            annotations,
            source_height=source_height,
            source_width=source_width,
        )
        return self.geometry.transform(image, mask)

    def _build_mask(
        self,
        annotations: list[CocoAnnotation],
        *,
        source_height: int,
        source_width: int,
    ) -> Image.Image:
        mask = np.zeros((source_height, source_width), dtype=np.uint8)
        for ann in annotations:
            if "segmentation" not in ann:
                continue
            cat_label = self.cat_id_to_label.get(ann["category_id"], 0)
            seg_mask = np.asarray(self.dataset.coco.annToMask(ann), dtype=np.uint8)
            if seg_mask.shape != mask.shape:
                raise ValueError(
                    "COCO segmentation mask dimensions must match the source image"
                )
            mask[seg_mask > 0] = cat_label
        return Image.fromarray(mask)


class CocoSegmentation(SpatialDataModule[Segmentation]):
    default_width: int = 256
    default_height: int = 256
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    num_classes: int = 81  # 80 object classes + background

    labels = COCO_LABELS

    def __init__(
        self,
        batch_size: int = 16,
        resize: tuple[int, int] = (256, 256),
        train_ann_file: str = "data/coco/annotations/instances_train2017.json",
        val_ann_file: str = "data/coco/annotations/instances_val2017.json",
        train_root: str = "data/coco/train2017",
        val_root: str = "data/coco/val2017",
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize
        self.train_ann_file = train_ann_file
        self.val_ann_file = val_ann_file
        self.train_root = train_root
        self.val_root = val_root

    def _dataset(self, train: bool) -> _SegmentationDataset:
        source = datasets.CocoDetection(
            root=self.train_root if train else self.val_root,
            annFile=self.train_ann_file if train else self.val_ann_file,
        )
        return _SegmentationDataset(
            source, SegmentationGeometry(normalized_image_transform(self.resize))
        )
