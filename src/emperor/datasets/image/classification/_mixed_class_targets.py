"""Class targets for the canonical seven-source image mix."""

from itertools import accumulate

import torch
from torch import Tensor

MIXED_IMAGE_CLASS_VOCABULARY = "mixed-image-classes-v1"

# Freeze the source order and local label ranges with the vocabulary version.
_SOURCE_CLASSES = (
    ("mnist", 10),
    ("fashion-mnist", 10),
    ("cifar10", 10),
    ("cifar100", 100),
    ("svhn", 10),
    ("image-net32", 1000),
    ("stl10", 0),
)
MIXED_IMAGE_CLASS_SOURCE_NAMES = tuple(name for name, _ in _SOURCE_CLASSES)
MIXED_IMAGE_LABELED_SOURCE_NAMES = tuple(
    name for name, count in _SOURCE_CLASSES if count > 0
)
_CLASS_COUNTS = tuple(count for _, count in _SOURCE_CLASSES)
_CLASS_OFFSETS = tuple(accumulate(_CLASS_COUNTS, initial=0))[:-1]
MIXED_IMAGE_CLASS_COUNT = sum(_CLASS_COUNTS)


def mixed_image_class_targets(source_ids: Tensor, local_class_ids: Tensor) -> Tensor:
    """Map native dense source IDs to disjoint class ranges, with -1 for STL-10."""
    if (
        source_ids.ndim != 1
        or source_ids.shape != local_class_ids.shape
        or source_ids.device != local_class_ids.device
        or source_ids.dtype != torch.long
        or local_class_ids.dtype != torch.long
    ):
        raise ValueError(
            "Mixed image source and local class IDs must be matching int64 vectors "
            "on the same device."
        )
    if ((source_ids < 0) | (source_ids >= len(_CLASS_COUNTS))).any():
        raise ValueError(
            "Mixed image source IDs are outside the canonical source tuple."
        )

    class_counts = local_class_ids.new_tensor(_CLASS_COUNTS)[source_ids]
    unlabeled = class_counts == 0
    invalid_labels = torch.where(
        unlabeled,
        local_class_ids != -1,
        (local_class_ids < 0) | (local_class_ids >= class_counts),
    )
    if invalid_labels.any():
        raise ValueError("Mixed image local class IDs are invalid for their sources.")

    class_offsets = local_class_ids.new_tensor(_CLASS_OFFSETS)[source_ids]
    return torch.where(unlabeled, -1, local_class_ids + class_offsets)
