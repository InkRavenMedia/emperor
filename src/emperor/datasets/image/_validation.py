from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image


class SegmentationMaskValidator:
    @staticmethod
    def validate_mask_channels(mask: Image.Image) -> None:
        if len(mask.getbands()) != 1:
            raise ValueError("segmentation masks must contain exactly one channel")

    @staticmethod
    def validate_annotation_shape(
        annotation_shape: tuple[int, ...], image_shape: tuple[int, ...]
    ) -> None:
        if annotation_shape != image_shape:
            raise ValueError(
                "COCO segmentation mask dimensions must match the source image"
            )
