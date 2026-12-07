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
from emperor.datasets.image.classification._mixed import MixedImageClassification
from emperor.datasets.image.classification._mnist import Mnist

__all__ = (
    "Mnist",
    "FashionMNIST",
    "Cifar10",
    "Cifar100",
    "ImageNet32",
    "JointImageBatch",
    "JointImageClassification",
    "JointImageClassificationWithSVHN",
    "MixedImageClassification",
)
