from copy import copy
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.layers import LayerState
from emperor.nn import Module
from emperor.transformer._config import (
    DisabledSelfAttentionConfig,
    TransformerDecoderLayerConfig,
)
from emperor.transformer._construction import TransformerConstructionMixin
from emperor.transformer._layers.sublayers import (
    FeedForwardLayer,
    TransformerSublayer,
)
from emperor.transformer._state import TransformerDecoderLayerState
from emperor.transformer._topology import TransformerLayout

if TYPE_CHECKING:
    from emperor.transformer.sequence_expansion import SequenceExpansionRecord


class _DecoderSelfAttentionLayer(TransformerSublayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        self.VALIDATOR.validate_model_input_state(
            state, TransformerDecoderLayerState, "Decoder self-attention"
        )
        state = cast(TransformerDecoderLayerState, state)
        output, _attention_weights, loss = self.model(
            q=state.hidden,
            k=state.hidden,
            v=state.hidden,
            k_padding_mask=state.target_key_padding_mask,
            attention_mask=state.target_attention_mask,
        )
        return self._commit_model_output(state, output, loss)


class _DecoderCrossAttentionLayer(TransformerSublayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        self.VALIDATOR.validate_model_input_state(
            state, TransformerDecoderLayerState, "Decoder cross-attention"
        )
        state = cast(TransformerDecoderLayerState, state)
        output, _attention_weights, loss = self.model(
            q=state.hidden,
            k=state.encoder_output,
            v=state.encoder_output,
            k_padding_mask=state.encoder_padding_mask,
            query_padding_mask=state.target_key_padding_mask,
            attention_mask=state.cross_attention_mask,
        )
        return self._commit_model_output(state, output, loss)


class TransformerDecoderLayer(TransformerConstructionMixin, Module):
    def __init__(
        self,
        cfg: "TransformerDecoderLayerConfig",
        overrides: "TransformerDecoderLayerConfig | None" = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_family(
            cfg, overrides, TransformerDecoderLayerConfig
        )
        self.cfg = self._override_config(cfg, overrides)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.layer_norm_position = self.cfg.layer_norm_position
        self.dropout_probability = cast(float, self.cfg.dropout_probability)
        self.residual_config = self.cfg.residual_config
        self.grouping = self._resolve_grouping(self.cfg)
        attention_config = self.cfg.self_attention_config
        assert attention_config is not None
        if isinstance(attention_config, DisabledSelfAttentionConfig):
            self.sequence_layout_config = copy(attention_config)
            self.self_attention_layer = None
        else:
            self.self_attention_layer = _DecoderSelfAttentionLayer(
                TransformerSublayer.build_config(
                    embedding_dim=self.embedding_dim,
                    owner_config=self.cfg,
                    model_config=attention_config,
                )
            )
        self.cross_attention_layer = self.__build_cross_attention_layer()
        self.feed_forward_layer = FeedForwardLayer(
            TransformerSublayer.build_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.feed_forward_config,
            ),
            batch_first=attention_config.batch_first_flag,
            causal_prefix_flag=TransformerLayout.requires_causal_prefix(self.cfg),
        )

    def __build_cross_attention_layer(self) -> _DecoderCrossAttentionLayer | None:
        if self.cfg.cross_attention_config is None:
            return None
        return _DecoderCrossAttentionLayer(
            TransformerSublayer.build_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.cross_attention_config,
            )
        )

    @property
    def self_attention_model(self) -> Module | None:
        if self.self_attention_layer is None:
            return None
        return self.self_attention_layer.model

    @property
    def cross_attention_model(self) -> Module | None:
        if self.cross_attention_layer is None:
            return None
        return self.cross_attention_layer.model

    @property
    def feed_forward_model(self) -> Module:
        return self.feed_forward_layer.model

    def forward(
        self,
        target_token_embeddings: Tensor,
        encoder_output: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        encoder_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        *,
        sequence_expansions: tuple["SequenceExpansionRecord", ...] = (),
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_decoder_layer_forward_inputs(
            self,
            target_token_embeddings,
            encoder_output,
            key_padding_mask,
        )
        self.VALIDATOR.validate_grouped_consumers(
            self,
            target_token_embeddings,
            key_padding_mask,
            attention_mask,
            cross_model=self.cross_attention_model,
            cross_attention_mask=encoder_attention_mask,
            encoder_output=encoder_output,
            encoder_padding_mask=encoder_padding_mask,
        )
        state = TransformerDecoderLayerState(
            hidden=target_token_embeddings,
            sequence_expansions=sequence_expansions,
            target_key_padding_mask=key_padding_mask,
            target_attention_mask=attention_mask,
            encoder_output=encoder_output,
            encoder_padding_mask=encoder_padding_mask,
            cross_attention_mask=encoder_attention_mask,
        )
        if self.self_attention_layer is not None:
            state = self.self_attention_layer(state)
        if self.cross_attention_layer is not None:
            state = self.cross_attention_layer(state)
        state = self.feed_forward_layer(state)
        loss = (
            state.loss
            if state.loss is not None
            else target_token_embeddings.new_zeros(())
        )
        return state.hidden, loss
