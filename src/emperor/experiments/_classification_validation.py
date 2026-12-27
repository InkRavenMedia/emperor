from torch import Tensor

from emperor.experiments._config_validation import ExperimentConfigValidator
from emperor.experiments._validation import ClusterExperimentValidator


class ClassificationOutputValidationMixin:
    TASK_NAME: str

    @classmethod
    def validate_output_pair(cls, output: tuple[object, ...]) -> None:
        if len(output) != 2:
            raise ValueError(
                f"{cls.TASK_NAME} tuple outputs must be a two-item tuple containing (logits, auxiliary_loss)."
            )

    @classmethod
    def validate_logits(cls, logits: object, labels: Tensor, num_classes: int) -> None:
        if not isinstance(logits, Tensor) or logits.ndim != 2:
            raise ValueError(
                f"{cls.TASK_NAME} logits must be a rank-2 tensor with shape [batch, classes]."
            )
        if logits.size(0) != labels.size(0):
            raise ValueError(
                f"{cls.TASK_NAME} logits and labels must share the batch dimension."
            )
        if logits.size(1) != num_classes:
            raise ValueError(
                f"{cls.TASK_NAME} logits class dimension must equal config.output_dim "
                f"({num_classes}), received {logits.size(1)}."
            )


class ClassifierExperimentValidator(
    ClusterExperimentValidator, ClassificationOutputValidationMixin
):
    TASK_NAME = "Classifier"

    @staticmethod
    def validate_batch_fields(batch: tuple[Tensor, Tensor]) -> None:
        if len(batch) != 2:
            raise ValueError(
                "ClassifierExperiment batches must contain (inputs, labels)."
            )

    @staticmethod
    def validate_batch_dimensions(inputs: object, labels: object) -> None:
        if not isinstance(inputs, Tensor) or inputs.ndim < 1:
            raise ValueError(
                "Classifier input must be a tensor with a batch dimension."
            )
        if not isinstance(labels, Tensor) or labels.ndim != 1:
            raise ValueError("Classifier labels must be a rank-1 tensor.")
        if inputs.size(0) != labels.size(0):
            raise ValueError(
                "Classifier inputs and labels must share the batch dimension."
            )


class SequenceClassifierExperimentValidator(
    ExperimentConfigValidator, ClassificationOutputValidationMixin
):
    TASK_NAME = "Sequence-classifier"

    @staticmethod
    def validate_batch_fields(batch: tuple[Tensor, Tensor]) -> None:
        if len(batch) != 2:
            raise ValueError(
                "SequenceClassifierExperiment batches must contain (tokens, labels)."
            )

    @staticmethod
    def validate_batch_dimensions(tokens: object, labels: object) -> None:
        if not isinstance(tokens, Tensor) or tokens.ndim != 2:
            raise ValueError("Sequence-classifier tokens must be a rank-2 tensor.")
        if not isinstance(labels, Tensor) or labels.ndim != 1:
            raise ValueError("Sequence-classifier labels must be a rank-1 tensor.")
        if tokens.size(0) != labels.size(0):
            raise ValueError(
                "Sequence-classifier tokens and labels must share the batch dimension."
            )
