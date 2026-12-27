from __future__ import annotations

from collections.abc import Mapping, Sequence


class DataModuleValidator:
    @staticmethod
    def validate_setup_stage(stage: str, hooks: Mapping[str, str]) -> None:
        if stage not in hooks:
            raise ValueError(f"Unsupported dataset setup stage: {stage!r}")

    @staticmethod
    def validate_available_stages(
        module: object, supported_stages: frozenset[str]
    ) -> None:
        if not supported_stages:
            raise NotImplementedError(
                f"{type(module).__name__} does not implement a dataset setup stage"
            )

    @staticmethod
    def validate_stage_support(
        module: object, stage: str, supported_stages: frozenset[str]
    ) -> None:
        if stage not in supported_stages:
            raise NotImplementedError(
                f"{type(module).__name__} does not support the {stage!r} stage"
            )

    @staticmethod
    def validate_validation_stage_support(
        module: object, supported_stages: frozenset[str]
    ) -> None:
        if not supported_stages.intersection({"fit", "validate"}):
            raise NotImplementedError(
                f"{type(module).__name__} does not support validation data"
            )

    @staticmethod
    def validate_dataset_ready(module: object, attribute: str, setup_hint: str) -> None:
        if not hasattr(module, attribute) or getattr(module, attribute) is None:
            raise RuntimeError(
                f"{type(module).__name__} {attribute} data is not ready; "
                f"{setup_hint} before requesting its loader"
            )


class DatasetMetadataValidator:
    @staticmethod
    def validate_dimension(name: str, value: object) -> None:
        minimum = 0 if name == "num_classes" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "non-negative" if minimum == 0 else "positive"
            raise ValueError(f"Resolved dataset {name} must be a {qualifier} integer.")


class VocabularyValidator:
    @staticmethod
    def validate_special_tokens(
        specials: Sequence[str], unknown_token: str, max_tokens: int | None
    ) -> None:
        if unknown_token not in specials or len(set(specials)) != len(specials):
            raise ValueError(
                "Special tokens must be unique and include the unknown token."
            )
        if max_tokens is not None and max_tokens < len(specials):
            raise ValueError("max_tokens must accommodate every special token.")


class TokenSequenceValidator(DataModuleValidator):
    @staticmethod
    def validate_batch_and_sequence_lengths(
        batch_size: int, sequence_length: int
    ) -> None:
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("batch_size and sequence_length must be positive.")

    @staticmethod
    def validate_label_vocabulary(vocabulary: object) -> None:
        if vocabulary is None:
            raise RuntimeError("Call setup before decoding token labels.")
