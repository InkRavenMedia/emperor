from collections.abc import Sequence
from typing import cast

from torch import Tensor

from emperor.datasets._validation import DataModuleValidator


class MaskedLanguageModelValidator(DataModuleValidator):
    @staticmethod
    def validate_masking_settings(
        mlm_probability: float, batch_size: int, sequence_length: int
    ) -> None:
        if not 0.0 <= mlm_probability <= 1.0:
            raise ValueError("mlm_probability must be between 0.0 and 1.0.")
        if batch_size <= 0 or sequence_length < 3:
            raise ValueError(
                "A positive batch size and at least three tokens are required."
            )

    @staticmethod
    def validate_dataset_vocabulary(vocab: object, special_token_ids: object) -> None:
        if vocab is None or special_token_ids is None:
            raise RuntimeError("Vocabulary must be built before the dataset.")

    @staticmethod
    def validate_loader_vocabulary(special_token_ids: object, vocab: object) -> None:
        if special_token_ids is None or vocab is None:
            raise RuntimeError("Vocabulary must be built before creating loaders.")


class MaskedTokenBatchValidator:
    @staticmethod
    def validate_nonempty_batch(batch: Sequence[object]) -> None:
        if len(batch) == 0:
            raise ValueError("MaskedLanguageModelingCollator received no samples.")

    @staticmethod
    def validate_single_tensor_sample(sample: object) -> None:
        if not (
            isinstance(sample, Sequence)
            and len(cast(Sequence[object], sample)) == 1
            and isinstance(sample[0], Tensor)
        ):
            raise TypeError(
                "MaskedLanguageModelingCollator expects tensors or "
                "single-tensor samples."
            )

    @staticmethod
    def validate_token_tensor_rank(token_ids: Tensor) -> None:
        if token_ids.dim() != 2:
            raise ValueError(
                "MaskedLanguageModelingCollator expects a 2D token tensor."
            )

    @staticmethod
    def validate_window_capacity(
        sequence_length: int, add_special_tokens: bool
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        if add_special_tokens and sequence_length < 3:
            raise ValueError(
                "sequence_length must be at least 3 when adding [CLS] and [SEP]."
            )
