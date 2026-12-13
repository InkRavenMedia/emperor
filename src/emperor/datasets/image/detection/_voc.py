from torch.utils.data import Dataset

from emperor.datasets.image._spatial import (
    VOC_LABELS,
    PairedImages,
    VOCAnnotation,
    VOCRecord,
    datasets,
)
from emperor.datasets.image._transforms import (
    ImageTransform,
    normalized_image_transform,
)

from ._targets import Detection, DetectionDataModule, Target, detection_target

_CLASS_TO_IDX = {name: index for index, name in enumerate(VOC_LABELS)}


class _DetectionDataset(Dataset[Detection]):
    def __init__(
        self, dataset: PairedImages[VOCRecord], image_transform: ImageTransform
    ) -> None:
        self.dataset = dataset
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Detection:
        image, record = self.dataset[index]
        transformed = self.image_transform(image)
        height, width = transformed.shape[-2:]
        return transformed, self._build_target(record["annotation"], width, height)

    @staticmethod
    def _build_target(annotation: VOCAnnotation, width: int, height: int) -> Target:
        scale_x = width / int(annotation["size"]["width"])
        scale_y = height / int(annotation["size"]["height"])
        objects = annotation.get("object", [])
        if isinstance(objects, dict):
            objects = [objects]
        boxes: list[list[float]] = []
        labels: list[int] = []
        for obj in objects:
            box = obj["bndbox"]
            boxes.append(
                [
                    float(box["xmin"]) * scale_x,
                    float(box["ymin"]) * scale_y,
                    float(box["xmax"]) * scale_x,
                    float(box["ymax"]) * scale_y,
                ]
            )
            labels.append(_CLASS_TO_IDX.get(obj["name"], 0))
        return detection_target(boxes, labels)


class VOCDetection(DetectionDataModule):
    default_width: int = 416
    default_height: int = 416
    num_channels: int = 3
    flattened_input_dim: int = default_width * default_height * num_channels
    num_classes: int = 21  # 20 object classes + background

    labels = VOC_LABELS

    def __init__(
        self,
        batch_size: int = 16,
        resize: tuple[int, int] = (416, 416),
        year: str = "2012",
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.resize = resize
        self.year = year

    def prepare_data(self) -> None:
        for split in ("train", "val"):
            datasets.VOCDetection(
                root=self.root, year=self.year, image_set=split, download=True
            )

    def _dataset(self, train: bool) -> _DetectionDataset:
        source = datasets.VOCDetection(
            root=self.root, year=self.year, image_set="train" if train else "val"
        )
        return _DetectionDataset(source, normalized_image_transform(self.resize))
