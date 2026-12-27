from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

from emperor.attention import (
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
)
from emperor.config import ConfigBase
from emperor.embedding.absolute import (
    TextLearnedPositionalEmbeddingConfig,
    TextSinusoidalPositionalEmbeddingConfig,
)
from emperor.embedding.hierarchical import (
    HierarchicalByteDecoderConfig,
    HierarchicalByteEmbeddingConfig,
)
from emperor.layers import LayerConfig, LayerStackConfig, RecurrentCompositionConfig
from emperor.transformer import TransformerDecoderLayerConfig
from emperor.transformer._topology import TransformerStackView

from ._config import HierarchicalLanguageModelConfig
from ._construction_validation import HierarchicalConstructionValidator


@runtime_checkable
class _SequentialBackbone(Protocol):
    sequential_backbone_config: Callable[[], ConfigBase]


@dataclass(frozen=True)
class ResolvedHierarchy:
    sequence_length: int
    max_batch: int
    max_token_bytes: int
    context_dim: int
    embedding: HierarchicalByteEmbeddingConfig
    backbone: ConfigBase
    decoding: HierarchicalByteDecoderConfig
    positions: (
        TextLearnedPositionalEmbeddingConfig
        | TextSinusoidalPositionalEmbeddingConfig
        | None
    )
    input_normalization: LayerConfig | None
    output_normalization: LayerConfig | None
    dropout: float


class HierarchicalConstructionMixin:
    VALIDATOR = HierarchicalConstructionValidator

    @classmethod
    def _resolve_config(cls, cfg: HierarchicalLanguageModelConfig) -> ResolvedHierarchy:
        cls.VALIDATOR.validate_positive_integer(cfg.sequence_length, "sequence_length")
        length = cast(int, cfg.sequence_length)
        embedding, decoding, context_dim, max_token_bytes = (
            cls._resolve_byte_components(cfg)
        )
        backbone = cfg.backbone_config
        cls.VALIDATOR.validate_backbone_config(backbone)
        backbone = cast(ConfigBase, backbone)
        stack = (
            backbone.sequential_backbone_config()
            if isinstance(backbone, _SequentialBackbone)
            else backbone
        )
        cls.VALIDATOR.validate_decoder_stack(stack)
        stack = cast(LayerStackConfig | RecurrentCompositionConfig, stack)
        cls.VALIDATOR.validate_independence(cfg)
        max_batch, rotary = cls._resolve_backbone(stack, context_dim, length)
        positions = cls._resolve_backbone_positions(
            cfg.position_config, context_dim, length, rotary
        )
        cls.VALIDATOR.validate_dropout_probability(cfg.dropout_probability)
        return ResolvedHierarchy(
            sequence_length=length,
            max_batch=max_batch,
            max_token_bytes=max_token_bytes,
            context_dim=context_dim,
            embedding=embedding,
            backbone=backbone,
            decoding=decoding,
            positions=positions,
            input_normalization=cls._normalization(
                cfg.embedding_normalization_config,
                context_dim,
                "embedding_normalization_config",
            ),
            output_normalization=cls._normalization(
                cfg.output_normalization_config,
                context_dim,
                "output_normalization_config",
            ),
            dropout=cast(float, cfg.dropout_probability),
        )

    @classmethod
    def _resolve_byte_components(
        cls, cfg: HierarchicalLanguageModelConfig
    ) -> tuple[
        HierarchicalByteEmbeddingConfig, HierarchicalByteDecoderConfig, int, int
    ]:
        embedding, decoding = cfg.embedding_config, cfg.decoding_config
        cls.VALIDATOR.validate_byte_component_types(embedding, decoding)
        embedding = cast(HierarchicalByteEmbeddingConfig, embedding)
        decoding = cast(HierarchicalByteDecoderConfig, decoding)
        cls.VALIDATOR.validate_positive_integer(
            embedding.byte_embedding_dim, "embedding_config.byte_embedding_dim"
        )
        byte_dim = cast(int, embedding.byte_embedding_dim)
        cls._resolve_dimension(
            decoding, "byte_embedding_dim", byte_dim, "decoding_config"
        )
        cls.VALIDATOR.validate_positive_integer(
            embedding.output_dim, "embedding_config.output_dim"
        )
        context_dim = cast(int, embedding.output_dim)
        cls._resolve_dimension(
            decoding, "conditioning_dim", context_dim, "decoding_config"
        )
        cls.VALIDATOR.validate_positive_integer(
            embedding.max_token_bytes, "embedding_config.max_token_bytes"
        )
        max_token_bytes = cast(int, embedding.max_token_bytes)
        cls.VALIDATOR.validate_token_byte_limits(max_token_bytes, decoding)
        return embedding, decoding, context_dim, max_token_bytes

    @classmethod
    def _resolve_backbone(
        cls,
        stack: LayerStackConfig | RecurrentCompositionConfig,
        context_dim: int,
        length: int,
    ) -> tuple[int, bool]:
        for dimension in ("input_dim", "output_dim"):
            cls._resolve_dimension(stack, dimension, context_dim, "backbone_config")
        batch_bounds: list[int] = []
        all_rotary = True
        for layer in TransformerStackView(stack).layers():
            cls.VALIDATOR.validate_causal_decoder_layer(layer)
            layer = cast(TransformerDecoderLayerConfig, layer)
            cls._resolve_dimension(
                layer, "embedding_dim", context_dim, "backbone_config"
            )
            attention = layer.self_attention_config
            cls.VALIDATOR.validate_backbone_attention_type(attention)
            attention = cast(MultiHeadAttentionConfig, attention)
            batch_bounds.append(
                cls._resolve_backbone_attention(attention, context_dim, length)
            )
            all_rotary = (
                all_rotary
                and isinstance(attention, SelfAttentionConfig)
                and attention.rotary_base is not None
            )
        cls.VALIDATOR.validate_backbone_attention_present(batch_bounds)
        return min(batch_bounds), all_rotary

    @classmethod
    def _resolve_backbone_attention(
        cls, attention: MultiHeadAttentionConfig, context_dim: int, length: int
    ) -> int:
        path = "backbone_config.self_attention_config"
        cls.VALIDATOR.validate_causal_batch_first_attention(attention, path)
        cls._resolve_dimension(attention, "embedding_dim", context_dim, path)
        cls.VALIDATOR.validate_attention_capacity(attention, path, length)
        return cast(int, attention.batch_size)

    @classmethod
    def _resolve_backbone_positions(
        cls, positions: ConfigBase | None, context_dim: int, length: int, rotary: bool
    ) -> (
        TextLearnedPositionalEmbeddingConfig
        | TextSinusoidalPositionalEmbeddingConfig
        | None
    ):
        cls.VALIDATOR.validate_position_type(positions, rotary)
        if positions is None:
            return None
        positions = cast(
            TextLearnedPositionalEmbeddingConfig
            | TextSinusoidalPositionalEmbeddingConfig,
            positions,
        )
        cls._resolve_dimension(
            positions, "embedding_dim", context_dim, "position_config"
        )
        cls.VALIDATOR.validate_position_capacity(positions.num_embeddings, length)
        return positions

    @classmethod
    def _normalization(
        cls, config: ConfigBase | None, context_dim: int, path: str
    ) -> LayerConfig | None:
        if config is None:
            return None
        cls.VALIDATOR.validate_normalization_type(config, path)
        cls._resolve_dimension(config, "input_dim", context_dim, path)
        cls._resolve_dimension(config, "output_dim", context_dim, path)
        return cast(LayerConfig, config)

    @classmethod
    def _resolve_dimension(
        cls, config: ConfigBase, name: str, expected: int, path: str
    ) -> None:
        value = getattr(config, name)
        if value is None:
            setattr(config, name, expected)
        else:
            cls.VALIDATOR.validate_dimension(value, name, expected, path)
