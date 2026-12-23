from emperor.experiments import ExperimentTask
from models.vit._datasets import image_datasets_by_task

DEFAULT_EXPERIMENT_TASK: ExperimentTask = ExperimentTask.IMAGE_CLASSIFICATION
DATASET_OPTIONS_BY_TASK: dict[ExperimentTask, list[type]] = image_datasets_by_task()
