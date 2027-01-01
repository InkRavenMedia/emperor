from copy import copy
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.attention import AttentionLayerState
from emperor.layers import LayerState
from emperor.nn import Module
from emperor.transformer._config import (
    DisabledSelfAttentionConfig,
    TransformerEncoderLayerConfig,
)
from emperor.transformer._construction import TransformerConstructionMixin
from emperor.transformer._layers.sublayers import (
    FeedForwardLayer,
    TransformerSublayer,
)
from emperor.transformer._state import TransformerEncoderLayerState
from emperor.transformer._topology import TransformerLayout

if TYPE_CHECKING:
    from emperor.transformer.sequence_expansion import SequenceExpansionRecord


class _EncoderSelfAttentionLayer(TransformerSublayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        self.VALIDATOR.validate_model_input_state(
            state, AttentionLayerState, "Encoder self-attention"
        )
        state = cast(AttentionLayerState, state)
        output, _attention_weights, loss = self.model(
            q=state.hidden,
            k=state.hidden,
            v=state.hidden,
            k_padding_mask=state.key_padding_mask,
            attention_mask=state.attention_mask,
        )
        return self._commit_model_output(state, output, loss)


class TransformerEncoderLayer(TransformerConstructionMixin, Module):
    def __init__(
        self,
        cfg: "TransformerEncoderLayerConfig",
        overrides: "TransformerEncoderLayerConfig | None" = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_family(
            cfg, overrides, TransformerEncoderLayerConfig
        )
        self.cfg = self._override_config(cfg, overrides)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.layer_norm_position = self.cfg.layer_norm_position
        self.dropout_probability = cast(float, self.cfg.dropout_probability)
        self.residual_config = self.cfg.residual_config
        self.grouping = self._resolve_grouping(self.cfg)
        attention_config = self.cfg.attention_config
        assert attention_config is not None
        if isinstance(attention_config, DisabledSelfAttentionConfig):
            self.sequence_layout_config = copy(attention_config)
            self.self_attention_layer = None
        else:
            self.self_attention_layer = _EncoderSelfAttentionLayer(
                TransformerSublayer.build_config(
                    embedding_dim=self.embedding_dim,
                    owner_config=self.cfg,
                    model_config=attention_config,
                )
            )
        self.feed_forward_layer = FeedForwardLayer(
            TransformerSublayer.build_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.feed_forward_config,
            ),
            batch_first=attention_config.batch_first_flag,
            causal_prefix_flag=TransformerLayout.requires_causal_prefix(self.cfg),
        )

    @property
    def self_attention_model(self) -> Module | None:
        if self.self_attention_layer is None:
            return None
        return self.self_attention_layer.model

    @property
    def feed_forward_model(self) -> Module:
        return self.feed_forward_layer.model

    def forward(
        self,
        source_token_embeddings: Tensor,
        source_key_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        sequence_expansions: tuple["SequenceExpansionRecord", ...] = (),
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_encoder_layer_forward_inputs(
            self,
            source_token_embeddings,
            source_key_padding_mask,
        )
        self.VALIDATOR.validate_grouped_consumers(
            self, source_token_embeddings, source_key_padding_mask, attention_mask
        )
        state = TransformerEncoderLayerState(
            hidden=source_token_embeddings,
            sequence_expansions=sequence_expansions,
            key_padding_mask=source_key_padding_mask,
            attention_mask=attention_mask,
        )
        if self.self_attention_layer is not None:
            state = self.self_attention_layer(state)
        state = self.feed_forward_layer(state)
        loss = (
            state.loss
            if state.loss is not None
            else source_token_embeddings.new_zeros(())
        )
        return state.hidden, loss
