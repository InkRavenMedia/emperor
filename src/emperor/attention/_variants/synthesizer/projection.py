from dataclasses import replace
from typing import TYPE_CHECKING

from torch import Tensor, nn

from emperor.attention._config import SynthesizerAttentionConfig, SynthesizerModeOptions
from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._ops.reshaping import AttentionReshaper

if TYPE_CHECKING:
    from emperor.attention._runtime import MultiHeadAttentionInputs


class SynthesizerProjector(ProjectorBase):
    query_model: nn.Module
    score_model: nn.Module

    def __init__(self, cfg: SynthesizerAttentionConfig) -> None:
        super().__init__(cfg)
        self.conditioned = cfg.mode is SynthesizerModeOptions.QUERY_CONDITIONED
        if self.conditioned:
            self.query_model = self._create_role_model("query")
            self.score_model = self._create_role_model("score")
        self.value_model = self._create_role_model("value")

    def _compute_qkv_projections(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> "MultiHeadAttentionInputs":
        state = attention_inputs.projection_state
        query = attention_inputs.query
        if self.conditioned:
            query = self._compute_projection(query, self.query_model, state)
        value = self._compute_projection(
            attention_inputs.value, self.value_model, state
        )
        return replace(attention_inputs, query=query, value=value)

    def query_logits(self, inputs: "MultiHeadAttentionInputs") -> Tensor:
        return self._compute_projection(
            inputs.query.relu(), self.score_model, inputs.projection_state
        )


class SynthesizerReshaper(AttentionReshaper):
    def reshape_qkv_for_attention(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> "MultiHeadAttentionInputs":
        # Only V is consumed as projected heads. Preserve the full query width
        # for the score model and expose source length on the key's second axis.
        batch = attention_inputs.value.size(1)
        values = self._split_heads(
            attention_inputs.value, batch * self.num_heads, self.v_head_dim
        )
        return replace(
            attention_inputs, key=attention_inputs.key.transpose(0, 1), value=values
        )
