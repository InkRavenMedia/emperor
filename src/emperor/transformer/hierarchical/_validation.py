from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor.embedding.hierarchical import (
    END_OF_DOCUMENT,
    END_OF_TOKEN,
    HAT_PROTOCOL_VERSION,
)

from ._construction_validation import HierarchicalConstructionValidator

if TYPE_CHECKING:
    from ._batch import TokenExample
    from ._records import HierarchicalTextGenerationOutput
    from ._reference import HatV2Reference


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

    @staticmethod
    def validate_checkpoint(
        module: nn.Module,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        *_: object,
    ) -> None:
        version = state_dict.get(prefix + "_hat_protocol_version")
        if (
            version is None
            or version.numel() != 1
            or version.item() != HAT_PROTOCOL_VERSION
        ):
            raise RuntimeError(
                "Incompatible HAT checkpoint protocol. Legacy independent embeddings "
                "and 258-symbol heads cannot be converted losslessly; use the original "
                "model or an explicit checkpoint conversion."
            )
        encoder = state_dict.get(prefix + "encoder.byte_embedding.weight")
        decoder = state_dict.get(prefix + "decoder.byte_embedding.weight")
        if (
            encoder is not None
            and decoder is not None
            and not torch.equal(encoder, decoder)
        ):
            raise RuntimeError(
                "Checkpoint contains conflicting shared character embeddings"
            )

    @staticmethod
    def validate_roll_context(roll_context: bool) -> None:
        if type(roll_context) is not bool:
            raise TypeError("roll_context must be bool")


class HierarchicalLanguageModelBatchValidator:
    @staticmethod
    def validate_examples(examples: Sequence["TokenExample"]) -> None:
        if not examples:
            raise ValueError("collation requires at least one example")

    @staticmethod
    def validate_maximum_tokens(maximum_tokens: int) -> None:
        if not maximum_tokens:
            raise ValueError("examples require at least one context/target pair")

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
    def validate_encoded_tokens(
        encoded_contexts: Sequence[bytes], encoded_targets: Sequence[bytes | None]
    ) -> None:
        if any(
            END_OF_TOKEN in value or END_OF_DOCUMENT in value
            for value in [*encoded_contexts, *encoded_targets]
            if value is not None
        ):
            raise ValueError(
                "contexts and target bytes must not contain reserved control symbols"
            )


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
    def validate_character_byte_count(
        character_byte_count: int, max_token_bytes: int
    ) -> None:
        if character_byte_count > max_token_bytes:
            raise ValueError("a Unicode character exceeds max_token_bytes")

    @staticmethod
    def validate_sequence_length(sequence_length: int) -> None:
        if type(sequence_length) is not int or sequence_length <= 0:
            raise ValueError("sequence_length must be a positive integer")

    @staticmethod
    def validate_split_long_tokens(split_long_tokens: bool) -> None:
        if type(split_long_tokens) is not bool:
            raise TypeError("split_long_tokens must be bool")

    @staticmethod
    def validate_word_byte_count(byte_count: int, max_token_bytes: int) -> None:
        if byte_count > max_token_bytes:
            raise ValueError(
                "word exceeds max_token_bytes; increase the bound or explicitly enable split_long_tokens"
            )


class HatV2ReferenceValidator:
    @staticmethod
    def validate_dimensions(reference: "HatV2Reference") -> None:
        from ._reference import HatV2Reference

        for dimension in fields(HatV2Reference):
            name = dimension.name
            value = getattr(reference, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
