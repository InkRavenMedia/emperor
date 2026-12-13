from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.config import ConfigBase, optional_field
from emperor.layers import LayerConfig
from emperor.transformer.sequence_expansion._config import SequenceExpansionConfig

if TYPE_CHECKING:
    from emperor.attention import (
        IndependentAttentionConfig,
        MixerAttentionConfig,
        SelfAttentionConfig,
        SoftMixtureAttentionConfig,
        SparseTopKAttentionConfig,
    )
    from emperor.layers import (
        LayerNormPositionOptions,
        LayerStackConfig,
        NormalizationOptions,
        RecurrentCompositionConfig,
        ResidualConfig,
    )
    from emperor.transformer._feed_forward.config import (
        FeedForwardConfig,
        SwiGLUFeedForwardConfig,
    )

    DecoderSelfAttentionConfig = (
        SelfAttentionConfig
        | SparseTopKAttentionConfig
        | SoftMixtureAttentionConfig
        | MixerAttentionConfig
    )
    DecoderCrossAttentionConfig = IndependentAttentionConfig | SparseTopKAttentionConfig


@dataclass
class TransformerEncoderLayerConfig(ConfigBase):
    embedding_dim: int | None = optional_field(
        "Token embedding dimension shared by attention and feed-forward."
    )
    layer_norm_position: "LayerNormPositionOptions | None" = optional_field(
        "Where layer normalization is applied within each sub-block."
    )
    dropout_probability: float | None = optional_field(
        "Dropout applied after each sub-block. Use 0.0 to disable."
    )
    residual_config: "ResidualConfig | None" = optional_field(
        "Optional residual connection config applied to every encoder sub-block join."
    )
    attention_config: "SelfAttentionConfig | SparseTopKAttentionConfig | SoftMixtureAttentionConfig | MixerAttentionConfig | None" = optional_field(  # noqa: E501
        "Supported self-processing configuration for the encoder attention sub-block."
    )
    feed_forward_config: "FeedForwardConfig | SwiGLUFeedForwardConfig | None" = (
        optional_field("Feed-forward configuration for the encoder sub-block.")
    )
    normalization: "NormalizationOptions | None" = optional_field(
        "Feature normalization used in every encoder sub-block. Defaults to RMS_NORM."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._layers.encoder import TransformerEncoderLayer

        return TransformerEncoderLayer


@dataclass
class TransformerEncoderBlockLayerConfig(LayerConfig):
    sequence_expansion_config: SequenceExpansionConfig | None = optional_field(
        "Experimental expansion before attention and residual capture; None disables it."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._layers.blocks import TransformerEncoderBlockLayer

        return TransformerEncoderBlockLayer


@dataclass
class TransformerDecoderLayerConfig(ConfigBase):
    embedding_dim: int | None = optional_field(
        "Token embedding dimension shared by attention and feed-forward."
    )
    layer_norm_position: "LayerNormPositionOptions | None" = optional_field(
        "Where layer normalization is applied within each sub-block."
    )
    dropout_probability: float | None = optional_field(
        "Dropout applied after each sub-block. Use 0.0 to disable."
    )
    residual_config: "ResidualConfig | None" = optional_field(
        "Optional residual connection config applied to every decoder sub-block join."
    )
    self_attention_config: "DecoderSelfAttentionConfig | None" = optional_field(
        "Self-attention configuration for the decoder sub-block."
    )
    cross_attention_config: "DecoderCrossAttentionConfig | None" = optional_field(
        "Cross-attention configuration querying encoder outputs."
    )
    feed_forward_config: "FeedForwardConfig | SwiGLUFeedForwardConfig | None" = (
        optional_field("Feed-forward configuration for the decoder sub-block.")
    )
    normalization: "NormalizationOptions | None" = optional_field(
        "Feature normalization used in every decoder sub-block. Defaults to RMS_NORM."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._layers.decoder import TransformerDecoderLayer

        return TransformerDecoderLayer


@dataclass
class TransformerDecoderBlockLayerConfig(LayerConfig):
    sequence_expansion_config: SequenceExpansionConfig | None = optional_field(
        "Experimental target expansion before attention and residual capture; None disables it."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._layers.blocks import TransformerDecoderBlockLayer

        return TransformerDecoderBlockLayer


@dataclass
class TransformerConfig(ConfigBase):
    encoder_stack_config: "LayerStackConfig | RecurrentCompositionConfig | None" = (
        optional_field("Generic encoder block-stack configuration.")
    )
    decoder_stack_config: "LayerStackConfig | RecurrentCompositionConfig | None" = (
        optional_field("Generic decoder block-stack configuration.")
    )
    final_normalization: "NormalizationOptions | None" = optional_field(
        "Final encoder/decoder feature normalization; None preserves LayerNorm."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._model import Transformer

        return Transformer
