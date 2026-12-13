"""Input contracts for batches, tokens and text continuations."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.embedding.hierarchical import END_OF_DOCUMENT, END_OF_TOKEN

from ._construction import HierarchicalConstructionValidator

if TYPE_CHECKING:
    from ._batch import TokenExample
    from ._records import HierarchicalTextGenerationOutput


class HierarchicalLanguageModelValidator(HierarchicalConstructionValidator):
    @classmethod
    def validate_batch(cls, batch: object, sequence_length: int) -> None:
        from ._batch import HierarchicalLanguageModelBatch

        if not isinstance(batch, HierarchicalLanguageModelBatch):
            raise TypeError("hierarchical mode requires HierarchicalLanguageModelBatch")
        cls.validate_masks(batch.attention_mask, batch.bos_mask, sequence_length)
        cls.validate_contexts(batch.context_texts, batch.attention_mask, batch.bos_mask)

    @staticmethod
    def validate_masks(mask: object, bos: object, sequence_length: int) -> None:
        if not isinstance(mask, Tensor) or mask.dtype != torch.bool or mask.ndim != 2:
            raise TypeError("attention_mask must be a rank-2 bool tensor")
        if min(mask.shape) <= 0 or mask.shape[1] > sequence_length:
            raise ValueError(
                "batch dimensions must be nonempty and fit sequence_length"
            )
        if not isinstance(bos, Tensor):
            raise TypeError("bos_mask must be a bool tensor")
        if (
            bos.dtype != torch.bool
            or bos.shape != mask.shape
            or bool((bos.to(mask.device) & ~mask).any())
        ):
            raise ValueError(
                "bos_mask must be bool, match attention_mask, and select valid positions"
            )
        if bool((~mask[:, :-1] & mask[:, 1:]).any()):
            raise ValueError("attention_mask must use right padding")
        if bool(bos[:, 1:].any()):
            raise ValueError("BOS is only valid at the beginning of a window")

    @staticmethod
    def validate_contexts(contexts: object, mask: Tensor, bos: Tensor) -> None:
        if (
            not isinstance(contexts, Sequence)
            or isinstance(contexts, str)
            or len(cast(Sequence[object], contexts)) != mask.shape[0]
            or any(
                not isinstance(row, Sequence)
                or isinstance(row, str)
                or len(cast(Sequence[object], row)) != mask.shape[1]
                for row in cast(Sequence[object], contexts)
            )
        ):
            raise ValueError("context_texts must match the batch/token mask shape")
        texts = cast(Sequence[Sequence[object]], contexts)
        for row in bos[:, 0].nonzero().flatten().cpu().unbind():
            if texts[int(row)][0] not in ("", b""):
                raise ValueError("BOS context must use the empty string placeholder")

    @staticmethod
    def validate_backbone_batch_size(group_row_count: int, max_batch: int) -> None:
        if group_row_count > max_batch:
            raise ValueError("backbone batch_size bound exceeded")

    @staticmethod
    def validate_token_bytes(completed: object, partial: object) -> None:
        if (
            not isinstance(completed, tuple)
            or any(
                not isinstance(token, bytes)
                for token in cast(tuple[object, ...], completed)
            )
            or not isinstance(partial, bytes)
        ):
            raise TypeError("continuation tokens must be raw bytes")

    @classmethod
    def validate_continuation(
        cls, result: "HierarchicalTextGenerationOutput", prompt_is_complete: bool
    ) -> None:
        if prompt_is_complete:
            raise ValueError("continuation already records its token boundaries")
        if result.stop_reason == "end_of_document":
            raise ValueError("cannot continue a terminated document")
        cls.validate_token_bytes(result.completed_tokens, result.partial_token)
        if b"".join(result.completed_tokens) + result.partial_token != result.data:
            raise ValueError(
                "continuation bytes must agree with its recorded token boundaries"
            )

    @staticmethod
    def validate_text_generation_limits(
        max_new_tokens: int, max_new_bytes: int, prompt_is_complete: bool
    ) -> None:
        for budget_name, budget in (
            ("max_new_tokens", max_new_tokens),
            ("max_new_bytes", max_new_bytes),
        ):
            if type(budget) is not int or budget < 0:
                raise ValueError(f"{budget_name} must be a non-negative integer")
        if type(prompt_is_complete) is not bool:
            raise TypeError("prompt_is_complete must be bool")


class HierarchicalLanguageModelBatchValidator:
    @staticmethod
    def validate_examples(examples: Sequence["TokenExample"]) -> int:
        if not examples:
            raise ValueError("collation requires at least one example")
        maximum_tokens = max(len(example["context_texts"]) for example in examples)
        if not maximum_tokens:
            raise ValueError("examples require at least one context/target pair")
        return maximum_tokens

    @staticmethod
    def validate_example(
        context_texts: Sequence[object],
        target_texts: Sequence[object],
        beginning_mask: Sequence[object],
    ) -> None:
        if (
            not context_texts
            or len(context_texts) != len(target_texts)
            or len(context_texts) != len(beginning_mask)
        ):
            raise ValueError(
                "context_texts, target_texts, and bos_mask must have equal nonzero lengths"
            )
        if any(not isinstance(text, (str, bytes)) for text in context_texts) or any(
            type(is_beginning) is not bool for is_beginning in beginning_mask
        ):
            raise TypeError(
                "contexts must be strings or bytes and BOS values must be bools"
            )

    @staticmethod
    def validate_and_encode_targets(
        context_texts: Sequence[str | bytes], target_texts: Sequence[str | bytes | None]
    ) -> list[bytes | None]:
        try:
            encoded_targets = [
                None
                if text is None
                else text
                if isinstance(text, bytes)
                else text.encode("utf-8")
                for text in target_texts
            ]
            encoded_contexts = [
                text if isinstance(text, bytes) else text.encode("utf-8")
                for text in context_texts
            ]
        except (AttributeError, UnicodeEncodeError) as error:
            raise ValueError(
                "contexts and targets must be valid UTF-8 strings (None targets mean EOS)"
            ) from error
        if any(
            END_OF_TOKEN in value or END_OF_DOCUMENT in value
            for value in [*encoded_contexts, *encoded_targets]
            if value is not None
        ):
            raise ValueError(
                "contexts and target bytes must not contain reserved control symbols"
            )
        return encoded_targets


class HierarchicalTextCodecValidator:
    @staticmethod
    def validate_max_token_bytes(max_token_bytes: int) -> None:
        if type(max_token_bytes) is not int or max_token_bytes <= 0:
            raise ValueError("max_token_bytes must be a positive integer")

    @staticmethod
    def validate_text(text: object) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

    @staticmethod
    def validate_character_byte_count(character: str, max_token_bytes: int) -> int:
        try:
            encoded_character = character.encode("utf-8")
            character_byte_count = len(encoded_character)
        except UnicodeEncodeError as error:
            raise ValueError("text must be valid UTF-8") from error
        if character_byte_count > max_token_bytes:
            raise ValueError("a Unicode character exceeds max_token_bytes")
        return character_byte_count

    @staticmethod
    def validate_sequence_length(sequence_length: int) -> None:
        if type(sequence_length) is not int or sequence_length <= 0:
            raise ValueError("sequence_length must be a positive integer")
