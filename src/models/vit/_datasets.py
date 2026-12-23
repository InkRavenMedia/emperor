from emperor.datasets.image.classification import (
    STL10,
    Cifar10,
    Cifar100,
    FashionMNIST,
    ImageNet32,
    JointImageClassification,
    JointImageClassificationWithSVHN,
    MixedImageClassification,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
    Mnist,
    STL10Unlabeled,
)
from emperor.experiments import ExperimentTask
from model_runtime.packages.datasets import masked_image_datasets


def image_datasets_by_task() -> dict[ExperimentTask, list[type]]:
    """Build fresh dataset lists for each ViT package."""
    return {
        ExperimentTask.IMAGE_CLASSIFICATION: [
            Mnist,
            FashionMNIST,
            Cifar10,
            Cifar100,
            ImageNet32,
            STL10,
        ],
        ExperimentTask.JOINT_IMAGE_CLASSIFICATION: [
            JointImageClassificationWithSVHN,
            JointImageClassification,
        ],
        ExperimentTask.MIXED_IMAGE_CLASSIFICATION: [
            MixedImageClassification,
            MixedImageClassificationExtended,
        ],
        ExperimentTask.MASKED_IMAGE_PRETRAINING: [
            *masked_image_datasets(),
            MixedImagePretrainingExtended,
            ImageNet32,
            STL10Unlabeled,
        ],
        ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION: [
            MixedImagePretrainingExtended,
        ],
    }
