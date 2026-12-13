"""Class targets for the canonical seven-source image mix."""

from itertools import accumulate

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
CLASS_COUNTS = tuple(count for _, count in _SOURCE_CLASSES)
CLASS_OFFSETS = tuple(accumulate(CLASS_COUNTS, initial=0))[:-1]
MIXED_IMAGE_CLASS_COUNT = sum(CLASS_COUNTS)
