from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.embedding.relative._validation import (
    RelativePositionalEmbeddingValidator,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.embedding.relative._config import DynamicPositionalBiasConfig


class DynamicPositionalBias(Module):
    VALIDATOR = RelativePositionalEmbeddingValidator

    def __init__(
        self,
        cfg: "DynamicPositionalBiasConfig",
        overrides: "DynamicPositionalBiasConfig | None" = None,
    ):
        super().__init__()
        self.cfg: DynamicPositionalBiasConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)

        self.embedding_dim: int = self.cfg.embedding_dim
        self.max_positions: int = self.cfg.max_positions
        self.num_heads: int = self.cfg.num_heads
        self.head_dim: int = self.embedding_dim // self.num_heads

        embedding_shape = (self.num_heads, self.head_dim, self.max_positions * 2 + 1)
        self.relative_positional_embeddings = self._init_parameter_bank(embedding_shape)

    def forward(
        self,
        query: Tensor,
        sequence_length: int,
        last: bool = False,
    ) -> Tensor:
        self.VALIDATOR.validate_forward_inputs(
            query,
            sequence_length,
            last=last,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
        )
        relative_position_logits = torch.einsum(
            "nhid,hdj->nhij", query, self.relative_positional_embeddings.to(query.dtype)
        )
        embedding_grid = self.__compute_embedding_grid(query, sequence_length, last)
        relative_offsets = self.__compute_relative_offsets(
            embedding_grid, relative_position_logits
        )
        aligned_relative_position_bias = relative_position_logits.gather(
            -1, relative_offsets
        )
        return aligned_relative_position_bias

    def __compute_embedding_grid(
        self,
        query: Tensor,
        source_sequence_length: int,
        last: bool,
    ) -> Tensor:
        _, _, target_sequence_length, _ = query.size()
        source_indices = torch.arange(source_sequence_length, device=query.device)
        source_positions_across_columns = source_indices[None, :]
        if last:
            last_target_position = source_sequence_length - 1
            return source_positions_across_columns - last_target_position
        target_indices = torch.arange(target_sequence_length, device=query.device)
        target_positions_down_rows = target_indices[:, None]
        return source_positions_across_columns - target_positions_down_rows

    def __compute_relative_offsets(
        self, embedding_grid: Tensor, relative_position_logits: Tensor
    ) -> Tensor:
        min_offset = -self.max_positions
        max_offset = self.max_positions
        bounded_offsets = torch.clamp(embedding_grid, min=min_offset, max=max_offset)
        table_indices = bounded_offsets + self.max_positions
        broadcastable_indices = table_indices[None, None, :, :]
        batch_size = relative_position_logits.size(0)
        num_heads = relative_position_logits.size(1)
        return broadcastable_indices.expand(batch_size, num_heads, -1, -1)
