from dataclasses import replace
from typing import TYPE_CHECKING

import torch.nn as nn
from torch import Tensor

from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._variants.self_attention.config import (
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
)
from emperor.attention._variants.self_attention.validation import SelfAttentionValidator

if TYPE_CHECKING:
    from emperor.attention._runtime import MultiHeadAttentionInputs


class SelfAttentionProjector(ProjectorBase):
    VALIDATOR = SelfAttentionValidator

    def __init__(self, cfg: SelfAttentionConfig) -> None:
        super().__init__(cfg)
        self.projection_strategy = cfg.projection_strategy
        self.qkv_model: nn.Module | None = None
        self.query_model: nn.Module | None = None
        self.key_value_model: nn.Module | None = None
        self.key_model: nn.Module | None = None
        self.value_model: nn.Module | None = None
        self.__build_projection_models()

    def _build_output_model(self) -> nn.Module:
        return self._create_model(self.embedding_dim, self.embedding_dim)

    def __build_projection_models(self) -> None:
        match self.projection_strategy:
            case SelfAttentionProjectionStrategy.FUSED:
                self.__build_fused_qkv_projection_model()
            case SelfAttentionProjectionStrategy.FUSED_KEY_VALUE:
                self.__build_query_and_fused_key_value_projection_models()
            case _:
                self.VALIDATOR.validate_separate_projection_strategy(
                    self.projection_strategy
                )
                self.__build_separate_qkv_projection_models()

    def __build_fused_qkv_projection_model(self) -> None:
        self.qkv_model = self._create_model(self.embedding_dim, self.embedding_dim * 3)

    def __build_query_and_fused_key_value_projection_models(self) -> None:
        self.query_model = self._create_model(self.embedding_dim, self.embedding_dim)
        self.key_value_model = self._create_model(
            self.embedding_dim, self.embedding_dim * 2
        )

    def __build_separate_qkv_projection_models(self) -> None:
        self.query_model = self._create_model(self.embedding_dim, self.embedding_dim)
        self.key_model = self._create_model(self.embedding_dim, self.embedding_dim)
        self.value_model = self._create_model(self.embedding_dim, self.embedding_dim)

    def _compute_qkv_projections(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        state = attention_inputs.projection_state
        match self.projection_strategy:
            case SelfAttentionProjectionStrategy.FUSED:
                assert self.qkv_model is not None
                fused = self._compute_projection(
                    attention_inputs.query, self.qkv_model, state
                )
                query, key, value = self.__split_self_attention_projection(fused)
            case SelfAttentionProjectionStrategy.FUSED_KEY_VALUE:
                assert self.query_model is not None and self.key_value_model is not None
                query = self._compute_projection(
                    attention_inputs.query, self.query_model, state
                )
                context = self._compute_projection(
                    attention_inputs.key, self.key_value_model, state
                )
                key, value = context.chunk(2, dim=-1)
            case _:
                self.VALIDATOR.validate_initialized_separate_strategy(
                    self.projection_strategy
                )
                assert self.query_model is not None
                assert self.key_model is not None and self.value_model is not None
                query = self._compute_projection(
                    attention_inputs.query, self.query_model, state
                )
                key = self._compute_projection(
                    attention_inputs.key, self.key_model, state
                )
                value = self._compute_projection(
                    attention_inputs.value, self.value_model, state
                )
        return replace(attention_inputs, query=query, key=key, value=value)

    def __split_self_attention_projection(
        self, qkv_projections: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        query, key, value = qkv_projections.chunk(3, dim=-1)
        return query, key, value
