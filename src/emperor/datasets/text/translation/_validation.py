from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from emperor.datasets._validation import DataModuleValidator

if TYPE_CHECKING:
    from emperor.datasets.text._wordpiece import WordPieceTokenizer

    from ._manifest import Multi30kFile


class Multi30kValidator(DataModuleValidator):
    @staticmethod
    def validate_language_pair(
        owner_name: str,
        supported_pair: tuple[str, ...],
        requested_pair: tuple[str, ...],
    ) -> None:
        if tuple(requested_pair) != tuple(supported_pair):
            raise ValueError(
                f"{owner_name} only supports the language pair "
                f"{supported_pair!r}; got {tuple(requested_pair)!r}."
            )

    @staticmethod
    def validate_translation_lengths(
        batch_size: int, source_sequence_length: int, target_sequence_length: int
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if source_sequence_length < 2 or target_sequence_length < 2:
            raise ValueError("source and target sequence lengths must be at least 2")

    @staticmethod
    def validate_translation_stage(stage: str, stages: frozenset[str]) -> None:
        if stage not in stages:
            raise ValueError(f"Unsupported Multi30k setup stage: {stage!r}")

    @staticmethod
    def validate_tokenizer_ready(tokenizer: object) -> None:
        if tokenizer is None:
            raise RuntimeError("Multi30k tokenizer is not prepared")

    @staticmethod
    def validate_parallel_line_counts(
        split: str, source_lines: Sequence[str], target_lines: Sequence[str]
    ) -> None:
        if len(source_lines) != len(target_lines):
            raise RuntimeError(
                f"Multi30k {split} source/target line counts do not match: "
                f"{len(source_lines)} != {len(target_lines)}."
            )

    @staticmethod
    def validate_loader_dataset(dataset: object) -> None:
        if dataset is None:
            raise RuntimeError("Call setup() before requesting a Multi30k data loader")

    @staticmethod
    def validate_archive_hash(actual_hash: str, file_spec: Multi30kFile) -> None:
        if actual_hash != file_spec.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {file_spec.filename}: expected "
                f"{file_spec.sha256}, got {actual_hash}."
            )

    @staticmethod
    def validate_prepared_text(
        has_expected_lines: bool, text_path: Path, expected_lines: int
    ) -> None:
        if not has_expected_lines:
            raise RuntimeError(
                f"Prepared {text_path.name} does not contain "
                f"{expected_lines} UTF-8 lines."
            )

    @staticmethod
    def validate_tokenizer_vocabulary(
        tokenizer: WordPieceTokenizer, vocab_size: int, specials: Sequence[str]
    ) -> None:
        if tokenizer.get_vocab_size() != vocab_size:
            raise RuntimeError(
                f"Expected an {vocab_size}-token vocabulary, got "
                f"{tokenizer.get_vocab_size()}."
            )
        for index, token in enumerate(specials):
            if tokenizer.token_to_id(token) != index:
                raise RuntimeError(f"Tokenizer assigned an unstable ID to {token}.")

    @staticmethod
    def validate_required_wordpiece_capacity(
        vocabulary_tokens: Sequence[str], vocab_size: int
    ) -> None:
        if len(vocabulary_tokens) > vocab_size:
            raise RuntimeError(
                "Multi30k contains more required WordPiece characters than the "
                f"configured {vocab_size}-token vocabulary can hold."
            )
