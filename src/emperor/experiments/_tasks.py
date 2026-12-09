from enum import StrEnum

from emperor.config import BaseOptions


class ExperimentTask(BaseOptions):
    IMAGE_CLASSIFICATION = 1
    BERT_PRETRAINING = 2
    TEXT_TRANSLATION = 3
    CAUSAL_LANGUAGE_MODELING = 4
    JOINT_IMAGE_CLASSIFICATION = 5
    MIXED_IMAGE_CLASSIFICATION = 6
    MASKED_IMAGE_PRETRAINING = 7
    IMAGE_CLASSIFICATION_RECONSTRUCTION = 8

    @property
    def uses_image_bundle(self) -> bool:
        """These tasks default to a bundled loader when no dataset is specified."""
        return self in (
            self.JOINT_IMAGE_CLASSIFICATION,
            self.MIXED_IMAGE_CLASSIFICATION,
            self.MASKED_IMAGE_PRETRAINING,
            self.IMAGE_CLASSIFICATION_RECONSTRUCTION,
        )


class ImageClassificationReconstructionObjective(StrEnum):
    CLASSIFICATION = "classification"
    RECONSTRUCTION = "reconstruction"
    BOTH = "both"


IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS = (
    "objective",
    "classifier_head_option",
    "classifier_head_bank_size",
    "reconstruction_loss_weight",
)


def experiment_task_name(task: ExperimentTask) -> str:
    return type(task).cli_name(task.name)


def experiment_task_label(task: ExperimentTask) -> str:
    return task.name.replace("_", " ").title()


def resolve_experiment_task(
    value: str | ExperimentTask | None,
) -> ExperimentTask | None:
    if value is None:
        return None
    if isinstance(value, ExperimentTask):
        return value
    return ExperimentTask.get_member(value)
