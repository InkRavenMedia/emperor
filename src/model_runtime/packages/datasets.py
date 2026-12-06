from __future__ import annotations

import re


def masked_image_datasets() -> list[type]:
    """Image loaders that supply pixel targets for masked reconstruction."""
    from emperor.datasets.image.classification import (
        Cifar10,
        Cifar100,
        FashionMNIST,
        JointImageClassification,
        JointImageClassificationWithSVHN,
        MixedImageClassification,
        Mnist,
    )

    return [
        MixedImageClassification,
        Mnist,
        FashionMNIST,
        Cifar10,
        Cifar100,
        JointImageClassificationWithSVHN,
        JointImageClassification,
    ]


def dataset_name(dataset: type) -> str:
    return dataset.__name__


def dataset_label(dataset: type) -> str:
    name = dataset_name(dataset)
    label = re.sub(r"(?<!^)(?=[A-Z])", " ", name).replace("_", " ")
    return re.sub(r"\s+", " ", label).strip()


def dataset_class_name_to_cli_name(name: str) -> str:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name)
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def dataset_cli_name(dataset: type) -> str:
    return dataset_class_name_to_cli_name(dataset_name(dataset))


def normalize_dataset_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


__all__ = [
    "dataset_class_name_to_cli_name",
    "dataset_cli_name",
    "dataset_label",
    "dataset_name",
    "masked_image_datasets",
    "normalize_dataset_name",
]
