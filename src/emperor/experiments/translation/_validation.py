from typing import cast

from torch import Tensor

from ._config_validation import TranslationConfigValidator
from ._records import TranslationBatch


class TranslationExperimentValidator(TranslationConfigValidator):
    @staticmethod
    def validate_batch_fields(batch: TranslationBatch) -> None:
        if len(batch) != 2:
            raise ValueError(
                "TranslationExperiment batches must contain (source_ids, target_ids)."
            )

    @staticmethod
    def validate_batch_dimensions(source_ids: object, target_ids: object) -> None:
        if (
            not isinstance(source_ids, Tensor)
            or not isinstance(target_ids, Tensor)
            or source_ids.ndim != 2
            or target_ids.ndim != 2
        ):
            raise ValueError(
                "Translation source and target IDs must be rank-2 tensors."
            )
        if target_ids.size(1) < 2:
            raise ValueError(
                "Translation target sequences must contain at least 2 IDs."
            )
        if source_ids.size(0) != target_ids.size(0):
            raise ValueError(
                "Translation source and target IDs must share the batch dimension."
            )

    @staticmethod
    def validate_output_pair(output: object) -> None:
        if not isinstance(output, tuple) or len(cast(tuple[object, ...], output)) != 2:
            raise ValueError(
                "Translation outputs must be a two-item tuple containing "
                "(logits, auxiliary_loss)."
            )

    @staticmethod
    def validate_logits(logits: object, labels: Tensor, vocab_size: int) -> None:
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(
                "Translation logits must be a rank-3 tensor with shape "
                "[batch, target sequence, vocabulary]."
            )
        if logits.shape[:2] != labels.shape:
            raise ValueError(
                "Translation logits and labels must share batch and target "
                "sequence dimensions."
            )
        if logits.size(-1) != vocab_size:
            raise ValueError(
                "Translation logits vocabulary dimension must equal "
                f"config.output_dim ({vocab_size}), received "
                f"{logits.size(-1)}."
            )
