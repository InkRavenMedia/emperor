"""Public Interface for supported image-classification datasets."""

from emperor.datasets.image.classification._cifar_10 import Cifar10
from emperor.datasets.image.classification._cifar_100 import Cifar100
from emperor.datasets.image.classification._fashion_mnist import FashionMNIST
from emperor.datasets.image.classification._imagenet32 import ImageNet32
from emperor.datasets.image.classification._joint import (
    JointImageBatch,
    JointImageClassification,
    JointImageClassificationWithSVHN,
)
from emperor.datasets.image.classification._mixed import (
    MixedImageClassification,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
)
from emperor.datasets.image.classification._mixed_class_targets import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
    mixed_image_class_targets,
)
from emperor.datasets.image.classification._mnist import Mnist
from emperor.datasets.image.classification._stl10 import STL10, STL10Unlabeled

__all__ = (
    "Mnist",
    "FashionMNIST",
    "Cifar10",
    "Cifar100",
    "ImageNet32",
    "STL10",
    "STL10Unlabeled",
    "JointImageBatch",
    "JointImageClassification",
    "JointImageClassificationWithSVHN",
    "MixedImageClassification",
    "MixedImageClassificationExtended",
    "MixedImagePretrainingExtended",
    "MIXED_IMAGE_CLASS_COUNT",
    "MIXED_IMAGE_CLASS_SOURCE_NAMES",
    "MIXED_IMAGE_CLASS_VOCABULARY",
    "MIXED_IMAGE_LABELED_SOURCE_NAMES",
    "mixed_image_class_targets",
)
