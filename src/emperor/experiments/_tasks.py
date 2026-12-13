from __future__ import annotations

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
    def command_name(self) -> str:
        return type(self).cli_name(self.name)

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").title()

    @classmethod
    def resolve(cls, value: str | ExperimentTask | None) -> ExperimentTask | None:
        if value is None or isinstance(value, ExperimentTask):
            return value
        return cls.get_member(value)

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
