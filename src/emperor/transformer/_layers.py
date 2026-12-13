from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.attention import AttentionLayerState
from emperor.layers import (
    ActivationOptions,
    Layer,
    LayerConfig,
    LayerState,
)
from emperor.nn import Module
from emperor.transformer._config import (
    TransformerDecoderLayerConfig,
    TransformerEncoderLayerConfig,
)
from emperor.transformer._feed_forward import FeedForward
from emperor.transformer._state import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from emperor.transformer._validation import TransformerValidator, validate_config_family
from emperor.transformer.sequence_expansion._block import SequenceExpansionBlockLayer
from emperor.transformer.sequence_expansion._validation import (
    TransformerDecoderBlockValidator,
    TransformerEncoderBlockValidator,
)

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.transformer._config import DecoderSelfAttentionConfig
    from emperor.transformer.sequence_expansion import SequenceExpansionRecord


class _TransformerSubLayer(Layer):
    def _accumulate_model_loss(
        self,
        state: LayerState,
        loss: Tensor | None,
    ) -> None:
        if loss is None:
            return
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )


class _EncoderSelfAttentionLayer(_TransformerSubLayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if not isinstance(state, AttentionLayerState):
            raise TypeError("Encoder self-attention requires an AttentionLayerState.")
        main_model_input = state.hidden
        output, _attention_weights, loss = self.model(
            q=main_model_input,
            k=main_model_input,
            v=main_model_input,
            k_padding_mask=state.key_padding_mask,
            attention_mask=state.attention_mask,
        )
        self._accumulate_model_loss(state, loss)
        state.hidden = output
        return state


class _DecoderSelfAttentionLayer(_TransformerSubLayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if not isinstance(state, TransformerDecoderLayerState):
            raise TypeError(
                "Decoder self-attention requires a TransformerDecoderLayerState."
            )
        main_model_input = state.hidden
        output, _attention_weights, loss = self.model(
            q=main_model_input,
            k=main_model_input,
            v=main_model_input,
            k_padding_mask=state.target_key_padding_mask,
            attention_mask=state.target_attention_mask,
        )
        self._accumulate_model_loss(state, loss)
        state.hidden = output
        return state


class _DecoderCrossAttentionLayer(_TransformerSubLayer):
    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if not isinstance(state, TransformerDecoderLayerState):
            raise TypeError(
                "Decoder cross-attention requires a TransformerDecoderLayerState."
            )
        main_model_input = state.hidden
        output, _attention_weights, loss = self.model(
            q=main_model_input,
            k=state.encoder_output,
            v=state.encoder_output,
            k_padding_mask=state.encoder_padding_mask,
            attention_mask=state.cross_attention_mask,
        )
        self._accumulate_model_loss(state, loss)
        state.hidden = output
        return state


class _FeedForwardLayer(_TransformerSubLayer):
    def __init__(
        self,
        cfg: LayerConfig,
        *,
        batch_first: bool | None,
        causal_prefix_flag: bool = False,
    ) -> None:
        super().__init__(cfg)
        self.batch_first = batch_first
        self.uses_soft_moe = (
            isinstance(self.model, FeedForward) and self.model.uses_soft_moe
        )
        self.causal_prefix_flag = causal_prefix_flag

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if (
            isinstance(self.model, FeedForward)
            and isinstance(
                state, (TransformerEncoderLayerState, TransformerDecoderLayerState)
            )
            and (self.uses_soft_moe or state.sequence_expansions)
        ):
            output, loss = self.model(
                state.hidden,
                padding_mask=state.expansion_padding_mask,
                batch_first=self.batch_first,
                causal_prefix_flag=self.causal_prefix_flag,
            )
        else:
            output, loss = self.model(state.hidden)
        self._accumulate_model_loss(state, loss)
        state.hidden = output
        return state


def _sub_layer_config(
    *,
    embedding_dim: int,
    owner_config: "TransformerEncoderLayerConfig | TransformerDecoderLayerConfig",
    model_config: "ConfigBase | None",
) -> LayerConfig:
    return LayerConfig(
        input_dim=embedding_dim,
        output_dim=embedding_dim,
        activation=ActivationOptions.DISABLED,
        residual_config=owner_config.residual_config,
        dropout_probability=owner_config.dropout_probability,
        layer_norm_position=owner_config.layer_norm_position,
        normalization=owner_config.normalization,
        gate_config=None,
        halting_config=None,
        memory_config=None,
        layer_model_config=model_config,
    )


class TransformerEncoderLayer(Module):
    VALIDATOR = TransformerValidator

    def __init__(
        self,
        cfg: "TransformerEncoderLayerConfig",
        overrides: "TransformerEncoderLayerConfig | None" = None,
    ) -> None:
        super().__init__()
        validate_config_family(cfg, overrides, TransformerEncoderLayerConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.layer_norm_position = self.cfg.layer_norm_position
        self.dropout_probability = cast(float, self.cfg.dropout_probability)
        self.residual_config = self.cfg.residual_config
        self.grouping = self.VALIDATOR.validate_encoder_layer(self)
        attention_config = cast("DecoderSelfAttentionConfig", self.cfg.attention_config)

        self.self_attention_layer = _EncoderSelfAttentionLayer(
            _sub_layer_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=attention_config,
            )
        )
        self.feed_forward_layer = _FeedForwardLayer(
            _sub_layer_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.feed_forward_config,
            ),
            batch_first=attention_config.batch_first_flag,
            causal_prefix_flag=getattr(
                self.cfg.attention_config, "causal_attention_mask_flag", False
            ),
        )

    @property
    def self_attention_model(self) -> Module:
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
        state = self.self_attention_layer(state)
        state = self.feed_forward_layer(state)
        loss = (
            state.loss
            if state.loss is not None
            else source_token_embeddings.new_zeros(())
        )
        return state.hidden, loss


def _expansion_context(
    state: LayerState,
) -> dict[str, tuple["SequenceExpansionRecord", ...]]:
    if (
        isinstance(state, (TransformerEncoderLayerState, TransformerDecoderLayerState))
        and state.sequence_expansions
    ):
        return {"sequence_expansions": state.sequence_expansions}
    return {}


class TransformerEncoderBlockLayer(SequenceExpansionBlockLayer):
    VALIDATOR = TransformerEncoderBlockValidator

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        source_key_padding_mask = None
        attention_mask = None
        if isinstance(state, AttentionLayerState):
            source_key_padding_mask = state.key_padding_mask
            attention_mask = state.attention_mask
        output, loss = self.model(
            state.hidden,
            source_key_padding_mask=source_key_padding_mask,
            attention_mask=attention_mask,
            **_expansion_context(state),
        )
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )
        state.hidden = output
        return state


class TransformerDecoderBlockLayer(SequenceExpansionBlockLayer):
    VALIDATOR = TransformerDecoderBlockValidator

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if not isinstance(state, TransformerDecoderLayerState):
            raise TypeError(
                "TransformerDecoderBlockLayer requires a TransformerDecoderLayerState."
            )
        output, loss = self.model(
            state.hidden,
            encoder_output=state.encoder_output,
            key_padding_mask=state.target_key_padding_mask,
            encoder_padding_mask=state.encoder_padding_mask,
            attention_mask=state.target_attention_mask,
            encoder_attention_mask=state.cross_attention_mask,
            **_expansion_context(state),
        )
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )
        state.hidden = output
        return state


class TransformerDecoderLayer(Module):
    VALIDATOR = TransformerValidator

    def __init__(
        self,
        cfg: "TransformerDecoderLayerConfig",
        overrides: "TransformerDecoderLayerConfig | None" = None,
    ) -> None:
        super().__init__()
        validate_config_family(cfg, overrides, TransformerDecoderLayerConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.layer_norm_position = self.cfg.layer_norm_position
        self.dropout_probability = cast(float, self.cfg.dropout_probability)
        self.residual_config = self.cfg.residual_config
        self.grouping = self.VALIDATOR.validate_decoder_layer(self)
        attention_config = cast(
            "DecoderSelfAttentionConfig", self.cfg.self_attention_config
        )

        self.self_attention_layer = _DecoderSelfAttentionLayer(
            _sub_layer_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=attention_config,
            )
        )
        self.cross_attention_layer = self.__build_cross_attention_layer()
        self.feed_forward_layer = _FeedForwardLayer(
            _sub_layer_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.feed_forward_config,
            ),
            batch_first=attention_config.batch_first_flag,
            causal_prefix_flag=any(
                getattr(attention, "causal_attention_mask_flag", False)
                for attention in (
                    self.cfg.self_attention_config,
                    self.cfg.cross_attention_config,
                )
            ),
        )

    def __build_cross_attention_layer(self) -> _DecoderCrossAttentionLayer | None:
        if self.cfg.cross_attention_config is None:
            return None
        return _DecoderCrossAttentionLayer(
            _sub_layer_config(
                embedding_dim=self.embedding_dim,
                owner_config=self.cfg,
                model_config=self.cfg.cross_attention_config,
            )
        )

    @property
    def self_attention_model(self) -> Module:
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
