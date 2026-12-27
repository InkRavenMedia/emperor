import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from emperor.datasets.image._spatial import PairedImages
from emperor.datasets.image._transforms import ImageTransform
from emperor.datasets.image._validation import SegmentationMaskValidator

Segmentation = tuple[Tensor, Tensor]


class SegmentationGeometry:
    VALIDATOR = SegmentationMaskValidator

    def __init__(self, image_transform: ImageTransform) -> None:
        self._image_transform = image_transform

    def transform(self, image: Image.Image, mask: Image.Image) -> Segmentation:
        transformed = self._image_transform(image)
        target_height, target_width = transformed.shape[-2:]
        self.VALIDATOR.validate_mask_channels(mask)
        resized = mask.resize((target_width, target_height), Image.Resampling.NEAREST)
        return transformed, torch.as_tensor(np.array(resized)).to(dtype=torch.long)


class SegmentationDataset(Dataset[Segmentation]):
    def __init__(
        self, dataset: PairedImages[Image.Image], geometry: SegmentationGeometry
    ) -> None:
        self.dataset = dataset
        self.geometry = geometry

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Segmentation:
        image, mask = self.dataset[index]
        return self.geometry.transform(image, mask)
