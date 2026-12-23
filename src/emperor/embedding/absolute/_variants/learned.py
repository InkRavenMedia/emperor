from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor

from emperor.embedding.absolute._base import AbsolutePositionalEmbeddingBase

if TYPE_CHECKING:
    from emperor.embedding.absolute._config import (
        ImageLearnedPositionalEmbeddingConfig,
        TextLearnedPositionalEmbeddingConfig,
    )


class LearnedPositionalEmbedding(AbsolutePositionalEmbeddingBase):
    def __init__(
        self,
        cfg: "TextLearnedPositionalEmbeddingConfig | ImageLearnedPositionalEmbeddingConfig",
        overrides: "TextLearnedPositionalEmbeddingConfig | ImageLearnedPositionalEmbeddingConfig | None" = None,
    ):
        super().__init__(cfg, overrides)
        self.padding_idx: int | None = self.cfg.padding_idx
        self.num_embeddings = self._get_num_embeddings()
        self.VALIDATOR.validate_padding_idx_bounds(
            padding_idx=self.padding_idx,
            num_embeddings=self.num_embeddings,
            model_name=type(self).__name__,
        )
        self.embedding_model = self.__initialize_embedding_model()

    def _get_num_embeddings(self) -> int:
        return self.num_embeddings

    def __initialize_embedding_model(self) -> nn.Embedding:
        embeddings = nn.Embedding(
            self.num_embeddings,
            self.embedding_dim,
            self.padding_idx,
        )
        nn.init.normal_(embeddings.weight, std=self.embedding_dim**-0.5)
        if self.padding_idx is not None:
            nn.init.constant_(embeddings.weight[self.padding_idx], 0)
        return embeddings


class TextLearnedPositionalEmbedding(LearnedPositionalEmbedding):
    def _get_num_embeddings(self) -> int:
        if self.padding_idx is None:
            return self.num_embeddings
        return self.num_embeddings + self.padding_idx + 1

    def forward(
        self,
        input_tokens: Tensor,
        incremental_state: dict[str, dict[str, Tensor | None]] | None = None,
        positions: Tensor | None = None,
    ) -> Tensor:
        self.VALIDATOR.validate_text_learned_forward_inputs(
            input_tokens,
            incremental_state=incremental_state,
            positions=positions,
            num_embeddings=self.embedding_model.num_embeddings,
        )
        positions = self.__resolve_positions(input_tokens, incremental_state, positions)
        return self.embedding_model(positions)

    def __resolve_positions(
        self,
        input_tokens: Tensor,
        incremental_state: dict[str, dict[str, Tensor | None]] | None,
        positions: Tensor | None,
    ) -> Tensor:
        if positions is not None:
            return positions
        if incremental_state is not None:
            return self.__make_incremental_position(input_tokens)
        return self._make_positions(input_tokens, self.padding_idx)

    def __make_incremental_position(self, input_tokens: Tensor) -> Tensor:
        batch_size = input_tokens.size(0)
        sequence_length = input_tokens.size(1)
        current_decoding_step = self.__calculate_current_decoding_step(
            sequence_length
        )
        single_step_position_shape = (batch_size, 1)
        single_step_position = input_tokens.new_full(
            single_step_position_shape,
            current_decoding_step,
            dtype=torch.long,
        )
        return single_step_position

    def __calculate_current_decoding_step(self, sequence_length: int) -> int:
        padding_idx = self.embedding_model.padding_idx
        if padding_idx is None:
            return sequence_length - 1
        return padding_idx + sequence_length


class ImageLearnedPositionalEmbedding(LearnedPositionalEmbedding):
    def __init__(
        self,
        cfg: "ImageLearnedPositionalEmbeddingConfig",
        overrides: "ImageLearnedPositionalEmbeddingConfig | None" = None,
    ):
        super().__init__(cfg, overrides)
        self.class_token_flag: bool = self.cfg.class_token_flag

    def _get_num_embeddings(self) -> int:
        if not self.cfg.class_token_flag:
            return self.num_embeddings
        return self.num_embeddings + 1

    def forward(self, patch_embeddings: Tensor) -> Tensor:
        self.VALIDATOR.validate_patch_embeddings(
            patch_embeddings,
            num_embeddings=self.embedding_model.num_embeddings,
            embedding_dim=self.embedding_dim,
        )
        position_indices = torch.arange(
            self.embedding_model.num_embeddings,
            device=patch_embeddings.device,
        )
        return self.embedding_model(position_indices) + patch_embeddings
