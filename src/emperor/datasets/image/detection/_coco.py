import torch
from torch.utils.data import Dataset

from emperor.datasets.image._spatial import (
    COCO_LABELS,
    CocoAnnotation,
    CocoSource,
    coco_label_ids,
    datasets,
)
from emperor.datasets.image._transforms import (
    ImageTransform,
    normalized_image_transform,
)

from ._targets import Detection, DetectionDataModule, Target, detection_target


class _DetectionDataset(Dataset[Detection]):
    def __init__(self, dataset: CocoSource, image_transform: ImageTransform) -> None:
        self.dataset = dataset
        self.image_transform = image_transform
        self.cat_id_to_label = coco_label_ids(dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Detection:
        image, annotations = self.dataset[idx]
        source_width, source_height = image.size
        image = self.image_transform(image)
        target = self._build_target(annotations)
        target["boxes"] = self._resize_boxes(
            target["boxes"],
            source_width=source_width,
            source_height=source_height,
            target_width=image.shape[-1],
            target_height=image.shape[-2],
        )
        return image, target

    @staticmethod
    def _resize_boxes(
        boxes: torch.Tensor,
        *,
        source_width: int,
        source_height: int,
        target_width: int,
        target_height: int,
    ) -> torch.Tensor:
        if boxes.numel() == 0:
            return boxes
        scale = boxes.new_tensor(
            [
                target_width / source_width,
                target_height / source_height,
                target_width / source_width,
                target_height / source_height,
            ]
        )
        return boxes * scale

    def _build_target(self, annotations: list[CocoAnnotation]) -> Target:
        boxes: list[list[float]] = []
        labels: list[int] = []
        for ann in annotations:
            if "bbox" not in ann:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label.get(ann["category_id"], 0))
        return detection_target(boxes, labels)


class CocoDetection(DetectionDataModule):
    default_width: int = 640
    default_height: int = 640
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    num_classes: int = 81  # 80 object classes + background

    labels = COCO_LABELS

    def __init__(
        self,
        batch_size: int = 8,
        resize: tuple[int, int] = (640, 640),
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

    def _dataset(self, train: bool) -> _DetectionDataset:
        source = datasets.CocoDetection(
            root=self.train_root if train else self.val_root,
            annFile=self.train_ann_file if train else self.val_ann_file,
        )
        return _DetectionDataset(source, normalized_image_transform(self.resize))
