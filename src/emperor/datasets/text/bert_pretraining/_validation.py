from collections.abc import Sequence

from torch import Tensor

from emperor.datasets._validation import DataModuleValidator
from emperor.datasets.text._bert_vocabulary import BERT_SPECIAL_TOKENS


class BertPretrainingValidator(DataModuleValidator):
    @staticmethod
    def validate_training_settings(
        sequence_length: int,
        batch_size: int,
        mlm_probability: float,
        random_next_probability: float,
    ) -> None:
        if sequence_length < 5:
            raise ValueError("sequence_length must be at least 5.")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        for name, value in (
            ("mlm_probability", mlm_probability),
            ("random_next_probability", random_next_probability),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0.0 and 1.0.")

    @staticmethod
    def validate_dataset_tokenizer(
        tokenizer: object, special_token_ids: object
    ) -> None:
        if tokenizer is None or special_token_ids is None:
            raise RuntimeError("Tokenizer must be built before the dataset.")

    @staticmethod
    def validate_loader_token_ids(special_token_ids: object) -> None:
        if special_token_ids is None:
            raise RuntimeError("Tokenizer must be built before creating loaders.")

    @staticmethod
    def validate_hierarchical_settings(
        batch_size: int,
        sequence_length: int,
        max_token_bytes: int,
        mlm_probability: float,
        random_next_probability: float,
        continuation_length: int = 0,
    ) -> None:
        if type(continuation_length) is not int or continuation_length < 0:
            raise ValueError("continuation_length must be a nonnegative integer.")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if type(sequence_length) is not int or sequence_length < (
            1 if continuation_length else 5
        ):
            raise ValueError("sequence_length must be at least 5 for BERT pairs.")
        if type(max_token_bytes) is not int or max_token_bytes < max(
            map(len, BERT_SPECIAL_TOKENS)
        ):
            raise ValueError("max_token_bytes must fit all BERT control markers.")
        if not 0.0 <= mlm_probability <= 1.0:
            raise ValueError("mlm_probability must be between 0 and 1.")
        if not 0.0 <= random_next_probability <= 1.0:
            raise ValueError("random_next_probability must be between 0 and 1.")

    @staticmethod
    def validate_prediction_length(length: int) -> None:
        if length < 1:
            raise ValueError(
                "continuation_length must be positive for predictive batches."
            )


class BertPairValidator:
    @staticmethod
    def validate_pair_sequence_length(sequence_length: int) -> None:
        if sequence_length < 5:
            raise ValueError("sequence_length must be at least 5 for BERT pairs.")

    @staticmethod
    def validate_nonempty_segments(
        tokens_a: Sequence[int], tokens_b: Sequence[int]
    ) -> None:
        if not tokens_a or not tokens_b:
            raise ValueError("Both sentence-pair segments must contain tokens.")

    @staticmethod
    def validate_random_next_probability(random_next_probability: float) -> None:
        if random_next_probability < 0.0 or random_next_probability > 1.0:
            raise ValueError("random_next_probability must be between 0.0 and 1.0.")


class BertBatchValidator:
    @staticmethod
    def validate_masked_word_pairs(
        pairs: Sequence[object], sequence_length: int
    ) -> None:
        if not pairs or sequence_length < 5:
            raise ValueError(
                "Masked-word batches require sentence pairs and at least five positions."
            )

    @staticmethod
    def validate_nonempty_batch(batch: Sequence[object]) -> None:
        if len(batch) == 0:
            raise ValueError("BertPretrainingCollator received no samples.")

    @staticmethod
    def validate_sample_fields(sample: Sequence[Tensor] | Tensor) -> None:
        if not isinstance(sample, Sequence) or len(sample) != 3:
            raise TypeError(
                "BertPretrainingCollator expects samples containing "
                "(input_ids, token_type_ids, next_sentence_label)."
            )
