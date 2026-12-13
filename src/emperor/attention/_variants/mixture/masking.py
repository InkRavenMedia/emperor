"""Private mixture-of-attention-heads masking implementation."""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.attention._ops.masking import Mask
from emperor.attention._runtime import AttentionRuntimeLayout
from emperor.attention._variants.mixture.validation import (
    MixtureOfAttentionHeadsValidator,
)

if TYPE_CHECKING:
    from emperor.attention._runtime import MultiHeadAttentionInputs
    from emperor.attention._variants.mixture.config import (
        MixtureAttentionConfig,
    )


class MixtureOfAttentionHeadsMask(Mask):
    VALIDATOR = MixtureOfAttentionHeadsValidator

    def __init__(self, cfg: "MixtureAttentionConfig") -> None:
        super().__init__(cfg)
        self.expert_branch_count = cfg.expert_branch_count

    def _validate_mask_shapes(
        self,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        runtime_layout: "AttentionRuntimeLayout",
    ) -> None:
        batch_size = runtime_layout.batch_size
        standard_branch_count = runtime_layout.branch_count(self.num_heads)
        expert_branch_count = standard_branch_count * self.expert_branch_count
        self.VALIDATOR.validate_mixture_mask_shapes(
            key_padding_mask,
            attention_mask,
            expected_key_padding_shape=(
                batch_size,
                runtime_layout.source_sequence_length,
            ),
            expected_attention_sequence_shape=(
                runtime_layout.target_sequence_length,
                runtime_layout.source_sequence_length,
            ),
            standard_branch_count=standard_branch_count,
            expert_branch_count=expert_branch_count,
        )

    def merge_padding_and_attention_mask(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        runtime_layout = attention_inputs.runtime_layout
        self.VALIDATOR.validate_attention_mask_merging_runtime_layout(runtime_layout)
        runtime_layout = cast(AttentionRuntimeLayout, runtime_layout)
        batch_size = runtime_layout.batch_size
        target_sequence_length = runtime_layout.target_sequence_length
        source_sequence_length = attention_inputs.key.size(-2)
        attention_mask = self.__normalize_attention_mask(
            attention_inputs.attention_mask,
            source_sequence_length,
            batch_size,
            target_sequence_length,
        )
        key_padding_mask = self.__normalize_key_padding_mask(
            attention_inputs.key_padding_mask,
            source_sequence_length,
            batch_size,
        )

        if key_padding_mask is None:
            merged_attention_mask = attention_mask
        elif attention_mask is None:
            merged_attention_mask = key_padding_mask
        else:
            merged_attention_mask = attention_mask + key_padding_mask
        return replace(
            attention_inputs,
            merged_attention_mask=merged_attention_mask,
        )

    def __normalize_attention_mask(
        self,
        attention_mask: Tensor | None,
        source_sequence_length: int,
        batch_size: int,
        target_sequence_length: int,
    ) -> Tensor | None:
        if attention_mask is None:
            return None

        expected_sequence_shape = (
            target_sequence_length,
            source_sequence_length,
        )
        if tuple(attention_mask.shape[-2:]) != expected_sequence_shape:
            raise RuntimeError(
                "attention_mask must have target/source dimensions "
                f"{expected_sequence_shape}, got {tuple(attention_mask.shape[-2:])}."
            )

        standard_branches = batch_size * self.num_heads
        expert_branches = standard_branches * self.expert_branch_count
        self.VALIDATOR.validate_mixture_attention_mask_rank(attention_mask)
        self.VALIDATOR.validate_mixture_attention_mask_leading_dimension(
            attention_mask, standard_branches, expert_branches
        )
        if attention_mask.ndim == 2 or attention_mask.size(0) == 1:
            return attention_mask.expand(expert_branches, -1, -1)
        if attention_mask.size(0) == expert_branches:
            return attention_mask

        # Every selected branch of a sample uses the same per-head mask.
        per_head = attention_mask.reshape(
            batch_size, self.num_heads, *expected_sequence_shape
        )
        per_expert = per_head.unsqueeze(1).expand(
            -1, self.expert_branch_count, -1, -1, -1
        )
        return per_expert.reshape(expert_branches, *expected_sequence_shape)

    def __normalize_key_padding_mask(
        self,
        key_padding_mask: Tensor | None,
        source_sequence_length: int,
        batch_size: int,
    ) -> Tensor | None:
        if key_padding_mask is None:
            return None

        expected_shape = (batch_size, source_sequence_length)
        if tuple(key_padding_mask.shape) != expected_shape:
            raise RuntimeError(
                f"key_padding_mask must have shape {expected_shape}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

        branch_count = batch_size * self.expert_branch_count * self.num_heads
        return key_padding_mask.repeat_interleave(
            self.expert_branch_count * self.num_heads,
            dim=0,
        ).reshape(branch_count, 1, source_sequence_length)
