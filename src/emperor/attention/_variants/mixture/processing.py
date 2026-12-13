"""Private mixture-of-attention-heads processing implementation."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.attention._ops.processing import MaskedAttentionProcessor
from emperor.attention._variants.mixture.validation import (
    MixtureOfAttentionHeadsValidator,
)

if TYPE_CHECKING:
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )
    from emperor.attention._variants.mixture.config import (
        MixtureAttentionConfig,
    )


class MixtureOfAttentionHeadsProcessor(MaskedAttentionProcessor):
    VALIDATOR = MixtureOfAttentionHeadsValidator

    def __init__(
        self,
        cfg: "MixtureAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        self.expert_branch_count = cfg.expert_branch_count
        self.kv_has_expert_axis = cfg.kv_has_expert_axis

    def compute_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> tuple[Tensor, Tensor | None]:
        attention_inputs = self.reshaper.reshape_before_attention(attention_inputs)
        runtime_layout = attention_inputs.runtime_layout
        attention_weights = self._compute_masked_attention_weights(attention_inputs)
        weighted_values = self.__compute_weighted_values(
            attention_inputs,
            attention_weights,
        )
        attention_output = self._compute_attention_output(
            weighted_values,
            attention_inputs.projection_state,
            runtime_layout,
        )

        return attention_output, None

    def _compute_raw_masked_attention_logits(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> Tensor:
        scaled_query = self._scale_query(attention_inputs.query)
        key = attention_inputs.key
        if not self.kv_has_expert_axis:
            key = key.unsqueeze(1)
        logits = torch.matmul(scaled_query, key.transpose(-2, -1))
        relative_logits = self._compute_relative_position_logits(
            scaled_query,
            key.size(-2),
            attention_inputs.runtime_layout,
            query_is_scaled=True,
        )
        if relative_logits is not None:
            logits = logits + relative_logits
        # Merge batch, expert and head axes to match the canonical mask.
        branch_logits = logits.flatten(0, 2)
        return self._add_attention_mask(
            branch_logits, attention_inputs.merged_attention_mask
        )

    def _compute_relative_position_logits(
        self,
        query: Tensor,
        source_sequence_length: int,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
        *,
        query_is_scaled: bool = False,
    ) -> Tensor | None:
        if self.relative_positional_embedding is None:
            return None
        batch_size = self._resolve_batch_size(runtime_layout)
        expected_leading_shape = (batch_size, self.expert_branch_count, self.num_heads)
        self.VALIDATOR.validate_relative_position_query_shape(
            query,
            expected_leading_shape,
        )

        target_sequence_length = query.size(-2)
        head_width = query.size(-1)
        flattened_query = query.contiguous().view(
            batch_size * self.expert_branch_count,
            self.num_heads,
            target_sequence_length,
            head_width,
        )
        relative_position_logits = super()._compute_relative_position_logits(
            flattened_query,
            source_sequence_length,
            runtime_layout,
            query_is_scaled=query_is_scaled,
        )
        assert relative_position_logits is not None
        return relative_position_logits.contiguous().view(
            batch_size,
            self.expert_branch_count,
            self.num_heads,
            target_sequence_length,
            source_sequence_length,
        )

    def __compute_weighted_values(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
        attention_weights: Tensor,
    ) -> Tensor:
        runtime_layout = attention_inputs.runtime_layout
        batch_size = self._resolve_batch_size(runtime_layout)
        target_sequence_length = self._resolve_target_sequence_length(runtime_layout)
        source_sequence_length = attention_inputs.value.size(-2)
        if self.kv_has_expert_axis:
            values_for_attention = attention_inputs.value
        else:
            values_for_attention = attention_inputs.value.unsqueeze(1)

        attention_weights = attention_weights.contiguous().view(
            batch_size,
            self.expert_branch_count,
            self.num_heads,
            target_sequence_length,
            source_sequence_length,
        )
        weighted_values = torch.matmul(attention_weights, values_for_attention)
        weighted_values = weighted_values.permute(3, 0, 1, 2, 4)
        weighted_values = weighted_values.contiguous()
        return weighted_values.view(
            target_sequence_length,
            batch_size,
            self.expert_branch_count,
            self.value_projection_dim,
        )
