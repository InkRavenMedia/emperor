from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.attention._ops.projection import ProjectorBase

if TYPE_CHECKING:
    from emperor.attention._config import (
        IndependentAttentionConfig,
    )
    from emperor.attention._runtime import MultiHeadAttentionInputs


class IndependentProjector(ProjectorBase):
    def __init__(self, cfg: "IndependentAttentionConfig") -> None:
        super().__init__(cfg)
        self.query_model = self._create_role_model("query")
        self.key_model = self._create_role_model("key")
        self.value_model = self._create_role_model("value")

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
