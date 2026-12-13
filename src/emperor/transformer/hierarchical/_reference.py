"""Explicit HAT v2 reference composition from reusable Emperor primitives."""

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TypedDict

    from emperor.attention import SelfAttentionConfig
    from emperor.layers import (
        AdditiveResidualConfig,
        LayerNormPositionOptions,
        LayerStackConfig,
        NormalizationOptions,
    )
    from emperor.transformer import SwiGLUFeedForwardConfig

    from ._config import HierarchicalLanguageModelConfig

    class _LayerSettings(TypedDict):
        embedding_dim: int
        layer_norm_position: LayerNormPositionOptions
        dropout_probability: float
        residual_config: AdditiveResidualConfig
        normalization: NormalizationOptions
        feed_forward_config: SwiGLUFeedForwardConfig


@dataclass(frozen=True, kw_only=True)
class HatV2Reference:
    """Build the Llama-family reference at an explicit experiment scale.

    RoPE base 10000, RMS epsilon 1e-5 and FFN rounding follow original Llama.
    HAT v2 does not separately specify these numerical defaults. Context and
    byte limits are execution bounds, not implicit word-boundary rules.
    """

    byte_dim: int
    backbone_dim: int
    byte_heads: int
    backbone_heads: int
    byte_layers: int
    backbone_layers: int
    max_token_bytes: int
    sequence_length: int
    batch_size: int
    ffn_multiple: int = 256

    def build(self) -> "HierarchicalLanguageModelConfig":
        from emperor.embedding.hierarchical import (
            OUTPUT_SYMBOLS,
            HierarchicalByteDecoderConfig,
            HierarchicalByteEmbeddingConfig,
        )
        from emperor.layers import (
            LayerConfig,
            LayerNormPositionOptions,
            NormalizationOptions,
        )
        from emperor.transformer import TransformerConfig

        from ._config import HierarchicalLanguageModelConfig

        for dimension in fields(HatV2Reference):
            name = dimension.name
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        maximum_words = self.batch_size * self.sequence_length
        backbone = self.__stack(
            self.backbone_dim,
            self.backbone_heads,
            self.backbone_layers,
            self.sequence_length,
            self.batch_size,
            causal=True,
        )
        encoder = self.__stack(
            self.byte_dim,
            self.byte_heads,
            self.byte_layers,
            self.max_token_bytes + 1,
            maximum_words,
            causal=False,
        )
        decoder = self.__stack(
            self.byte_dim,
            self.byte_heads,
            self.byte_layers,
            self.max_token_bytes + 1,
            maximum_words,
            causal=True,
        )
        return HierarchicalLanguageModelConfig(
            sequence_length=self.sequence_length,
            embedding_config=HierarchicalByteEmbeddingConfig(
                byte_embedding_dim=self.byte_dim,
                output_dim=self.backbone_dim,
                max_token_bytes=self.max_token_bytes,
                byte_position_config=None,
                encoder_config=TransformerConfig(
                    final_normalization=NormalizationOptions.RMS_NORM,
                    encoder_stack_config=encoder,
                ),
                projection_config=self.__projection(self.byte_dim, self.backbone_dim),
            ),
            decoding_config=HierarchicalByteDecoderConfig(
                conditioning_dim=self.backbone_dim,
                byte_embedding_dim=self.byte_dim,
                max_token_bytes=self.max_token_bytes,
                byte_position_config=None,
                decoder_config=TransformerConfig(
                    final_normalization=NormalizationOptions.RMS_NORM,
                    decoder_stack_config=decoder,
                ),
                conditioning_projection_config=self.__projection(
                    self.backbone_dim, self.byte_dim
                ),
                output_projection_config=self.__projection(
                    self.byte_dim, OUTPUT_SYMBOLS
                ),
            ),
            backbone_config=backbone,
            position_config=None,
            embedding_normalization_config=None,
            output_normalization_config=LayerConfig(
                input_dim=self.backbone_dim,
                output_dim=self.backbone_dim,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=NormalizationOptions.RMS_NORM,
            ),
            dropout_probability=0.0,
        )

    def __stack(
        self,
        dimension: int,
        heads: int,
        depth: int,
        maximum: int,
        maximum_batch: int,
        *,
        causal: bool,
    ) -> "LayerStackConfig":
        from emperor.layers import (
            ActivationOptions,
            AdditiveResidualConfig,
            LastLayerBiasOptions,
            LayerNormPositionOptions,
            LayerStackConfig,
            NormalizationOptions,
        )
        from emperor.transformer import (
            SwiGLUFeedForwardConfig,
            TransformerDecoderBlockLayerConfig,
            TransformerDecoderLayerConfig,
            TransformerEncoderBlockLayerConfig,
            TransformerEncoderLayerConfig,
        )

        attention = self.__attention(dimension, heads, maximum, maximum_batch, causal)
        ffn_multiple = self.ffn_multiple
        intermediate_dim = (
            (8 * dimension // 3 + ffn_multiple - 1) // ffn_multiple
        ) * ffn_multiple
        arguments: _LayerSettings = {
            "embedding_dim": dimension,
            "layer_norm_position": LayerNormPositionOptions.BEFORE,
            "dropout_probability": 0.0,
            "residual_config": AdditiveResidualConfig(),
            "normalization": NormalizationOptions.RMS_NORM,
            "feed_forward_config": SwiGLUFeedForwardConfig(
                input_dim=dimension,
                output_dim=dimension,
                hidden_dim=intermediate_dim,
            ),
        }
        layer = (
            TransformerDecoderLayerConfig(self_attention_config=attention, **arguments)
            if causal
            else TransformerEncoderLayerConfig(attention_config=attention, **arguments)
        )
        block = (
            TransformerDecoderBlockLayerConfig
            if causal
            else TransformerEncoderBlockLayerConfig
        )
        return LayerStackConfig(
            input_dim=dimension,
            hidden_dim=dimension,
            output_dim=dimension,
            num_layers=depth,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=True,
            layer_config=block(
                activation=ActivationOptions.DISABLED,
                dropout_probability=0.0,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                layer_model_config=layer,
            ),
        )

    def __attention(
        self, dimension: int, heads: int, maximum: int, maximum_batch: int, causal: bool
    ) -> "SelfAttentionConfig":
        import torch

        from emperor.attention import (
            SelfAttentionConfig,
            SelfAttentionProjectionStrategy,
        )

        return SelfAttentionConfig(
            batch_size=maximum_batch,
            num_heads=heads,
            embedding_dim=dimension,
            query_key_projection_dim=dimension,
            value_projection_dim=dimension,
            source_sequence_length=maximum,
            target_sequence_length=maximum,
            target_dtype=torch.float32,
            dropout_probability=0.0,
            zero_attention_flag=False,
            causal_attention_mask_flag=causal,
            add_key_value_bias_flag=False,
            average_attention_weights_flag=False,
            return_attention_weights_flag=False,
            batch_first_flag=True,
            projection_model_config=self.__projection(dimension, dimension),
            projection_strategy=SelfAttentionProjectionStrategy.FUSED,
            rotary_base=10000.0,
        )

    @staticmethod
    def __projection(input_dim: int, output_dim: int) -> "LayerStackConfig":
        from emperor.layers import (
            ActivationOptions,
            LastLayerBiasOptions,
            LayerConfig,
            LayerNormPositionOptions,
            LayerStackConfig,
        )
        from emperor.linears import LinearLayerConfig

        return LayerStackConfig(
            input_dim=input_dim,
            hidden_dim=output_dim,
            output_dim=output_dim,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DISABLED,
            apply_output_postprocessing_flag=False,
            layer_config=LayerConfig(
                activation=ActivationOptions.DISABLED,
                dropout_probability=0.0,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                layer_model_config=LinearLayerConfig(bias_flag=False),
            ),
        )
