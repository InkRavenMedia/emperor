from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import (
    LayerConfig,
    LayerNormalizationDelegate,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.nn import Module
from emperor.transformer._config import TransformerConfig, TransformerDecoderLayerConfig
from emperor.transformer._construction import TransformerConstructionMixin
from emperor.transformer._state import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from emperor.transformer._topology import (
    StackConfig,
    StackLayers,
    TransformerLayerConfig,
    TransformerLayout,
    TransformerStackView,
)

if TYPE_CHECKING:
    from emperor.layers import LayerState


class Transformer(TransformerConstructionMixin, Module):
    def __init__(
        self,
        cfg: TransformerConfig,
        overrides: TransformerConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_family(cfg, overrides, TransformerConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_transformer(self)
        self.__layout = self.__resolve_layout()

        self.encoder_model = self.__build_stack_if_configured(
            self.cfg.encoder_stack_config
        )
        self.decoder_model = self.__build_stack_if_configured(
            self.cfg.decoder_stack_config
        )
        self.encoder_layer_norm = self.__build_final_norm(self.cfg.encoder_stack_config)
        self.decoder_layer_norm = self.__build_final_norm(self.cfg.decoder_stack_config)

    @classmethod
    def __stack_layers(cls, stack: StackConfig | None, path: str) -> StackLayers:
        layers: list[TransformerLayerConfig] = []
        for location, config in TransformerStackView(stack, path).entries():
            if isinstance(config, TransformerLayerConfig):
                layers.append(config)
            else:
                cls.VALIDATOR.validate_stack_entry(location, config)
        return tuple(layers)

    def __resolve_layout(self) -> TransformerLayout:
        encoder = self.__stack_layers(
            self.cfg.encoder_stack_config, "TransformerConfig.encoder_stack_config"
        )
        decoder = self.__stack_layers(
            self.cfg.decoder_stack_config, "TransformerConfig.decoder_stack_config"
        )
        cross_attention = any(
            isinstance(layer, TransformerDecoderLayerConfig)
            and layer.cross_attention_config is not None
            for layer in decoder
        )
        self.VALIDATOR.validate_decoder_cross_attention_has_encoder(
            self.cfg.encoder_stack_config, cross_attention
        )
        for layer in (*encoder, *decoder):
            self._resolve_grouping(layer)

        source_axes = TransformerLayout.batch_axes(encoder)
        target_axes = TransformerLayout.batch_axes(decoder)
        if cross_attention:
            target_axes.update(source_axes)
        self.VALIDATOR.validate_connected_axes(source_axes, target_axes)
        return TransformerLayout.from_axes(
            source_axes,
            target_axes,
            source_self_disabled=TransformerLayout.has_disabled_self(encoder),
            target_self_disabled=TransformerLayout.has_disabled_self(decoder),
            uses_cross_attention=cross_attention,
            ignores_cross_masks=not cross_attention
            and any(
                isinstance(layer, TransformerDecoderLayerConfig) for layer in decoder
            ),
        )

    @staticmethod
    def __build_stack_if_configured(stack_config: StackConfig | None) -> Module | None:
        if stack_config is None:
            return None
        return stack_config.build()

    def __build_final_norm(
        self, stack_config: StackConfig | None
    ) -> LayerNormalizationDelegate | None:
        if stack_config is None:
            return None
        return LayerNormalizationDelegate(
            LayerConfig(
                input_dim=stack_config.output_dim,
                output_dim=stack_config.output_dim,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=self.cfg.final_normalization
                or NormalizationOptions.LAYER_NORM,
            )
        )

    def forward(
        self,
        source_token_embeddings: Tensor | None = None,
        target_token_embeddings: Tensor | None = None,
        source_attention_mask: Tensor | None = None,
        target_attention_mask: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        source_key_padding_mask: Tensor | None = None,
        target_key_padding_mask: Tensor | None = None,
        encoder_key_padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_transformer_forward_inputs(
            self, source_token_embeddings, target_token_embeddings
        )
        self.VALIDATOR.validate_recurrent_layout(
            self.__layout, source_token_embeddings, target_token_embeddings
        )
        if self.__layout.source_self_disabled:
            self.VALIDATOR.validate_disabled_self_mask(source_attention_mask)
        if self.__layout.target_self_disabled:
            self.VALIDATOR.validate_disabled_self_mask(target_attention_mask)
        encoder_state = self.__run_encoder_if_present(
            source_token_embeddings=source_token_embeddings,
            source_key_padding_mask=source_key_padding_mask,
            attention_mask=source_attention_mask,
        )
        encoder_output = None if encoder_state is None else encoder_state.hidden
        encoder_attention_mask, encoder_key_padding_mask = self.__cross_attention_masks(
            encoder_state, encoder_attention_mask, encoder_key_padding_mask
        )
        decoder_state = self.__run_decoder_if_present(
            target_token_embeddings=target_token_embeddings,
            encoder_output=encoder_output,
            target_key_padding_mask=target_key_padding_mask,
            encoder_key_padding_mask=encoder_key_padding_mask,
            attention_mask=target_attention_mask,
            encoder_attention_mask=encoder_attention_mask,
        )
        final_state = decoder_state if decoder_state is not None else encoder_state
        assert final_state is not None
        total_loss = self.__sum_present_losses(encoder_state, decoder_state)
        return final_state.hidden, total_loss

    def __run_encoder_if_present(
        self,
        source_token_embeddings: Tensor | None,
        source_key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
    ) -> "LayerState | None":
        if self.encoder_model is None:
            return None
        assert (
            source_token_embeddings is not None and self.encoder_layer_norm is not None
        )
        state = TransformerEncoderLayerState(
            hidden=source_token_embeddings,
            key_padding_mask=source_key_padding_mask,
            attention_mask=attention_mask,
        )
        state = self.encoder_model(state)
        return self.encoder_layer_norm.before_model(state)

    def __cross_attention_masks(
        self,
        encoder_state: "LayerState | None",
        attention_mask: Tensor | None,
        key_padding_mask: Tensor | None,
    ) -> tuple[Tensor | None, Tensor | None]:
        if self.__layout.ignores_cross_masks:
            return None, None
        if (
            self.decoder_model is None
            or not isinstance(encoder_state, TransformerEncoderLayerState)
            or not encoder_state.sequence_expansions
        ):
            return attention_mask, key_padding_mask
        if self.__layout.uses_cross_attention and attention_mask is not None:
            self.VALIDATOR.validate_expanded_memory_mask(
                attention_mask, encoder_state.hidden.size(1)
            )
        expanded_padding = self.__expanded_encoder_padding_mask(
            encoder_state, key_padding_mask
        )
        return attention_mask, expanded_padding

    def __expanded_encoder_padding_mask(
        self, state: TransformerEncoderLayerState, padding: Tensor | None
    ) -> Tensor:
        expanded_padding = state.key_padding_mask
        assert expanded_padding is not None
        if padding is None:
            return expanded_padding
        original_padding = state.sequence_expansions[0].input_padding_mask
        original_length = original_padding.size(1)
        self.VALIDATOR.validate_expanded_encoder_padding_mask(
            padding, state.hidden, original_length
        )
        if padding.size(1) == original_length:
            padding = self.__compact_encoder_padding_mask(
                padding, original_padding, state.hidden.size(1)
            )
        return padding.masked_fill(
            expanded_padding.to(padding.device),
            True if padding.dtype == torch.bool else -torch.inf,
        )

    def __compact_encoder_padding_mask(
        self, padding: Tensor, original_padding: Tensor, output_length: int
    ) -> Tensor:
        original_valid = ~original_padding.to(padding.device)
        compacted_positions = original_valid.cumsum(1) - 1
        batch_indices, token_indices = original_valid.nonzero(as_tuple=True)
        compacted_padding = padding.new_zeros(padding.size(0), output_length)
        return compacted_padding.index_put(
            (batch_indices, compacted_positions[batch_indices, token_indices]),
            padding[batch_indices, token_indices],
        )

    def __run_decoder_if_present(
        self,
        target_token_embeddings: Tensor | None,
        encoder_output: Tensor | None,
        target_key_padding_mask: Tensor | None,
        encoder_key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        encoder_attention_mask: Tensor | None,
    ) -> "LayerState | None":
        if self.decoder_model is None:
            return None
        assert (
            target_token_embeddings is not None and self.decoder_layer_norm is not None
        )
        state = TransformerDecoderLayerState(
            hidden=target_token_embeddings,
            target_key_padding_mask=target_key_padding_mask,
            target_attention_mask=attention_mask,
            encoder_output=encoder_output,
            encoder_padding_mask=encoder_key_padding_mask,
            cross_attention_mask=encoder_attention_mask,
        )
        state = self.decoder_model(state)
        return self.decoder_layer_norm.before_model(state)

    @staticmethod
    def __sum_present_losses(
        encoder_state: "LayerState | None",
        decoder_state: "LayerState | None",
    ) -> Tensor:
        states = [
            state for state in (encoder_state, decoder_state) if state is not None
        ]
        losses = [state.loss for state in states if state.loss is not None]
        if losses:
            return sum(losses[1:], losses[0])
        return states[-1].hidden.new_zeros(())
