"""Independent query, key and value projections."""

from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.attention._ops.projection import ProjectorBase

if TYPE_CHECKING:
    from emperor.attention._runtime import MultiHeadAttentionInputs
    from emperor.attention._variants.independent.config import (
        IndependentAttentionConfig,
    )


class IndependentProjector(ProjectorBase):
    def __init__(self, cfg: "IndependentAttentionConfig") -> None:
        super().__init__(cfg)
        self.query_model = self._create_model(
            self.embedding_dim, self.query_key_projection_dim
        )
        self.key_model = self._create_model(
            self.embedding_dim, self.query_key_projection_dim
        )
        self.value_model = self._create_model(
            self.embedding_dim, self.value_projection_dim
        )

    def _compute_qkv_projections(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        state = attention_inputs.projection_state
        query = self._compute_projection(
            attention_inputs.query, self.query_model, state
        )
        key = self._compute_projection(attention_inputs.key, self.key_model, state)
        value = self._compute_projection(
            attention_inputs.value, self.value_model, state
        )
        return replace(attention_inputs, query=query, key=key, value=value)
