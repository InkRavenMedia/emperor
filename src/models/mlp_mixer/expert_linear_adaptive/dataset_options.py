from emperor.datasets.image.classification import (
    Cifar10,
    Cifar100,
    FashionMNIST,
    MixedImageClassification,
    Mnist,
)
from emperor.datasets.text.bert_pretraining import (
    WikiText2BertHierarchical,
    WikiText103BertHierarchical,
)
from emperor.experiments import ExperimentTask
from model_runtime.packages.datasets import masked_image_datasets

DEFAULT_EXPERIMENT_TASK: ExperimentTask = ExperimentTask.IMAGE_CLASSIFICATION
DATASET_OPTIONS_BY_TASK: dict[ExperimentTask, list[type]] = {
    DEFAULT_EXPERIMENT_TASK: [Mnist, FashionMNIST, Cifar10, Cifar100],
    ExperimentTask.BERT_PRETRAINING: [
        WikiText103BertHierarchical,
        WikiText2BertHierarchical,
    ],
    ExperimentTask.MIXED_IMAGE_CLASSIFICATION: [MixedImageClassification],
    ExperimentTask.MASKED_IMAGE_PRETRAINING: masked_image_datasets(),
}
