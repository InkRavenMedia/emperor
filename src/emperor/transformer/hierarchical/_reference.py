"""Explicit HAT v2 reference composition from reusable Emperor primitives."""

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


def hat_v2_reference_config(
    *,
    byte_dim: int,
    backbone_dim: int,
    byte_heads: int,
    backbone_heads: int,
    byte_layers: int,
    backbone_layers: int,
    max_token_bytes: int,
    sequence_length: int,
    batch_size: int,
    ffn_multiple: int = 256,
) -> "HierarchicalLanguageModelConfig":
    """Build the Llama-family reference, without choosing an experiment scale.

    RoPE base 10000, RMS epsilon 1e-5 and FFN rounding follow original Llama;
    HAT v2 does not separately specify these numerical defaults. Context and
    byte limits are execution bounds, not implicit word-boundary rules.
    """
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

    dimensions = dict(
        byte_dim=byte_dim,
        backbone_dim=backbone_dim,
        byte_heads=byte_heads,
        backbone_heads=backbone_heads,
        byte_layers=byte_layers,
        backbone_layers=backbone_layers,
        max_token_bytes=max_token_bytes,
        sequence_length=sequence_length,
        batch_size=batch_size,
        ffn_multiple=ffn_multiple,
    )
    for name, value in dimensions.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    maximum_words = batch_size * sequence_length
    backbone = _reference_stack(
        backbone_dim,
        backbone_heads,
        backbone_layers,
        sequence_length,
        batch_size,
        causal=True,
        ffn_multiple=ffn_multiple,
    )
    encoder = _reference_stack(
        byte_dim,
        byte_heads,
        byte_layers,
        max_token_bytes + 1,
        maximum_words,
        causal=False,
        ffn_multiple=ffn_multiple,
    )
    decoder = _reference_stack(
        byte_dim,
        byte_heads,
        byte_layers,
        max_token_bytes + 1,
        maximum_words,
        causal=True,
        ffn_multiple=ffn_multiple,
    )
    return HierarchicalLanguageModelConfig(
        sequence_length=sequence_length,
        embedding_config=HierarchicalByteEmbeddingConfig(
            byte_embedding_dim=byte_dim,
            output_dim=backbone_dim,
            max_token_bytes=max_token_bytes,
            byte_position_config=None,
            encoder_config=TransformerConfig(
                final_normalization=NormalizationOptions.RMS_NORM,
                encoder_stack_config=encoder,
            ),
            projection_config=_projection(byte_dim, backbone_dim),
        ),
        decoding_config=HierarchicalByteDecoderConfig(
            conditioning_dim=backbone_dim,
            byte_embedding_dim=byte_dim,
            max_token_bytes=max_token_bytes,
            byte_position_config=None,
            decoder_config=TransformerConfig(
                final_normalization=NormalizationOptions.RMS_NORM,
                decoder_stack_config=decoder,
            ),
            conditioning_projection_config=_projection(backbone_dim, byte_dim),
            output_projection_config=_projection(byte_dim, OUTPUT_SYMBOLS),
        ),
        backbone_config=backbone,
        position_config=None,
        embedding_normalization_config=None,
        output_normalization_config=LayerConfig(
            input_dim=backbone_dim,
            output_dim=backbone_dim,
            layer_norm_position=LayerNormPositionOptions.BEFORE,
            normalization=NormalizationOptions.RMS_NORM,
        ),
        dropout_probability=0.0,
    )


def _reference_stack(
    dimension: int,
    heads: int,
    depth: int,
    maximum: int,
    maximum_batch: int,
    *,
    causal: bool,
    ffn_multiple: int,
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

    attention = _reference_attention(dimension, heads, maximum, maximum_batch, causal)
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


def _reference_attention(
    dimension: int, heads: int, maximum: int, maximum_batch: int, causal: bool
) -> "SelfAttentionConfig":
    import torch

    from emperor.attention import SelfAttentionConfig, SelfAttentionProjectionStrategy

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
        projection_model_config=_projection(dimension, dimension),
        projection_strategy=SelfAttentionProjectionStrategy.FUSED,
        rotary_base=10000.0,
    )


def _projection(input_dim: int, output_dim: int) -> "LayerStackConfig":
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
