"""Private attention processing operations."""

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._shapes import AttentionValidatorBase
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import (
        AttentionProjectionState,
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )


class ProcessorBase(Module):
    VALIDATOR = AttentionValidatorBase
    projector: "ProjectorBase"

    def __init__(
        self,
        cfg: "MultiHeadAttentionConfig",
        projector: "ProjectorBase",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        object.__setattr__(self, "projector", projector)
        self.reshaper = reshaper
        self.num_heads = cast(int, cfg.num_heads)
        self.batch_size = cast(int, cfg.batch_size)
        self.embedding_dim = cast(int, cfg.embedding_dim)
        self.dropout_probability = cast(float, cfg.dropout_probability)
        self.target_sequence_length = cast(int, cfg.target_sequence_length)
        self.query_key_projection_dim = (
            cfg.query_key_projection_dim or self.embedding_dim
        )
        self.value_projection_dim = cfg.value_projection_dim or self.embedding_dim
        self.qk_head_dim = self.query_key_projection_dim // self.num_heads
        self.v_head_dim = self.value_projection_dim // self.num_heads
        relative_config = cfg.relative_positional_embedding_config
        self.relative_positional_embedding: nn.Module | None = (
            relative_config.build() if relative_config is not None else None
        )

    def _resolve_batch_size(self, layout: "AttentionRuntimeLayout | None") -> int:
        return layout.batch_size if layout is not None else self.batch_size

    def _resolve_target_sequence_length(
        self, layout: "AttentionRuntimeLayout | None"
    ) -> int:
        return (
            layout.target_sequence_length
            if layout is not None
            else self.target_sequence_length
        )

    def _is_single_batch(self, attention_output: Tensor) -> bool:
        return attention_output.size(0) == 1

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
        real_source_sequence_length = (
            runtime_layout.real_source_sequence_length
            if runtime_layout is not None
            else source_sequence_length
        )
        scaled_query = query if query_is_scaled else query * query.size(-1) ** -0.5
        prepared_query, restore_shape = self.__prepare_relative_position_query(
            scaled_query, real_source_sequence_length, runtime_layout
        )
        logits = self.relative_positional_embedding(
            prepared_query,
            sequence_length=real_source_sequence_length,
        )
        return self.__restore_and_pad_relative_position_logits(
            logits, restore_shape, source_sequence_length
        )

    def __prepare_relative_position_query(
        self,
        query: Tensor,
        real_source_sequence_length: int,
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> tuple[Tensor, tuple[int, ...] | None]:
        self.VALIDATOR.validate_standard_relative_position_query_shape(
            query, self.num_heads
        )
        uses_flattened_batch_head_layout = query.dim() == 3
        if uses_flattened_batch_head_layout:
            return self.__reshape_flattened_head_query(
                query, real_source_sequence_length, runtime_layout
            )
        return query, None

    def __reshape_flattened_head_query(
        self,
        query: Tensor,
        real_source_sequence_length: int,
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> tuple[Tensor, tuple[int, ...]]:
        batch_size = self._resolve_batch_size(runtime_layout)
        target_sequence_length = query.size(-2)
        branch_count = query.size(0)
        expected_branch_count = batch_size * self.num_heads
        self.VALIDATOR.validate_relative_position_query_branch_count(
            branch_count, expected_branch_count
        )
        query_head_dimension = query.size(-1)
        prepared_query_shape = (
            batch_size,
            self.num_heads,
            target_sequence_length,
            query_head_dimension,
        )
        prepared_query = query.contiguous().view(prepared_query_shape)
        restore_shape = (
            branch_count,
            target_sequence_length,
            real_source_sequence_length,
        )
        return prepared_query, restore_shape

    def __restore_and_pad_relative_position_logits(
        self,
        logits: Tensor,
        restore_shape: tuple[int, ...] | None,
        source_sequence_length: int,
    ) -> Tensor:
        if restore_shape is not None:
            logits = logits.contiguous().view(restore_shape)
        # Chunk memories have no individual token position; their relative bias is zero.
        synthetic_position_count = source_sequence_length - logits.size(-1)
        synthetic_position_padding = (0, synthetic_position_count)
        return F.pad(logits, synthetic_position_padding)

    def _compute_attention_output(
        self,
        weighted_values: Tensor,
        state: "AttentionProjectionState",
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> Tensor:
        attention_output = self.projector.compute_output_projection(
            weighted_values, state
        )
        embedding_dim = self.embedding_dim
        batch_size = self._resolve_batch_size(runtime_layout)
        target_sequence_length = (
            runtime_layout.target_sequence_length
            if runtime_layout is not None
            else attention_output.size(0) // batch_size
        )
        return attention_output.view(target_sequence_length, batch_size, embedding_dim)

    def compute_attention(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> tuple[Tensor, Tensor | None]:
        raise NotImplementedError("compute_attention must be implemented by subclass.")


class MaskedAttentionProcessor(ProcessorBase):
    """Attention with explicit score, normalization and dropout stages."""

    def _compute_masked_attention_weights(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> Tensor:
        logits = self._compute_raw_masked_attention_logits(attention_inputs)
        weights = self._compute_normalized_attention_weights(logits)
        return F.dropout(weights, p=self.dropout_probability, training=self.training)

    def _compute_raw_masked_attention_logits(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> Tensor:
        raise NotImplementedError

    @staticmethod
    def _compute_normalized_attention_weights(raw_attention_logits: Tensor) -> Tensor:
        fully_masked_rows = torch.isneginf(raw_attention_logits).all(
            dim=-1, keepdim=True
        )
        safe_logits = raw_attention_logits.masked_fill(fully_masked_rows, 0.0)
        weights = F.softmax(safe_logits, dim=-1)
        return weights.masked_fill(fully_masked_rows, 0.0)

    @staticmethod
    def _scale_query(query: Tensor) -> Tensor:
        return query * query.size(-1) ** -0.5

    @staticmethod
    def _add_attention_mask(logits: Tensor, mask: Tensor | None) -> Tensor:
        return logits if mask is None else logits + mask
