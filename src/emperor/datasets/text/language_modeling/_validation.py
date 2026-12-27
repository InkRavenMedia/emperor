from emperor.datasets._validation import DataModuleValidator
from emperor.transformer.hierarchical import HierarchicalTextCodec


class CausalLanguageModelValidator(DataModuleValidator):
    @staticmethod
    def validate_batch_and_sequence_lengths(
        batch_size: int, sequence_length: int
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be greater than 0.")

    @staticmethod
    def validate_dataset_vocabulary(vocabulary: object) -> None:
        if vocabulary is None:
            raise RuntimeError("Vocabulary must be built before the dataset.")

    @staticmethod
    def validate_decoding_vocabulary(vocabulary: object) -> None:
        if vocabulary is None:
            raise RuntimeError("Vocabulary must be built before decoding IDs.")


class HierarchicalWikiTextValidator(DataModuleValidator):
    @staticmethod
    def validate_window_dimensions(
        batch_size: int, sequence_length: int, max_token_bytes: int
    ) -> None:
        for name, value in (
            ("batch_size", batch_size),
            ("sequence_length", sequence_length),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        HierarchicalTextCodec.VALIDATOR.validate_max_token_bytes(max_token_bytes)
