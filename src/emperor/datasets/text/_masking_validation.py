from collections.abc import Mapping, Sequence

import torch


class BertVocabularyValidator:
    @staticmethod
    def validate_special_tokens(
        token_to_index: Mapping[str, int], specials: Sequence[str]
    ) -> None:
        missing = [token for token in specials if token not in token_to_index]
        if missing:
            raise KeyError(f"Missing BERT special tokens in vocabulary: {missing}")


class MaskedTokenPolicyValidator:
    @staticmethod
    def validate_probabilities(
        mlm_probability: float,
        mask_replace_probability: float,
        random_replace_probability: float,
    ) -> None:
        probabilities = {
            "mlm_probability": mlm_probability,
            "mask_replace_probability": mask_replace_probability,
            "random_replace_probability": random_replace_probability,
        }
        for name, probability in probabilities.items():
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0.")
        if mask_replace_probability + random_replace_probability > 1.0:
            raise ValueError(
                "mask_replace_probability + random_replace_probability must be <= 1.0."
            )

    @staticmethod
    def validate_vocabulary_size(vocab_size: int, max_special_id: int) -> None:
        if vocab_size <= max_special_id:
            raise ValueError(
                "vocab_size must be greater than every BERT special token id."
            )


class MaskingRandomnessValidator:
    @staticmethod
    def validate_checkpoint_seed(seed: object) -> None:
        if type(seed) is not int:
            raise ValueError("Masking checkpoint requires an integer seed.")

    @staticmethod
    def validate_stream_state(name: str, kind: str, value: object) -> None:
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Expected a tensor for {name} {kind} state.")

    @staticmethod
    def validate_stream_seed(
        name: str, kind: str, actual_seed: int, expected_seed: int
    ) -> None:
        if actual_seed != expected_seed:
            raise ValueError(f"{name} {kind} state has a mismatched seed.")
