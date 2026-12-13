"""Resolve build-only geometry and causal backbone policies before allocating children."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from typing import Protocol, runtime_checkable

from emperor.attention import (
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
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
from emperor.transformer._topology import (
    TransformerStackView,
    TransformerTopologyValidator,
)

from ._config import HierarchicalLanguageModelConfig


@runtime_checkable
class _SequentialBackbone(Protocol):
    sequential_backbone_config: Callable[[], ConfigBase]


@dataclass(frozen=True)
class ResolvedHierarchy:
    """Builder inputs after binding dimensions on the model's private config."""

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


class HierarchicalConstructionValidator:
    TOPOLOGY_VALIDATOR = TransformerTopologyValidator

    @staticmethod
    def validate_config_types(cfg: object, overrides: object) -> None:
        if not isinstance(cfg, HierarchicalLanguageModelConfig):
            raise TypeError("cfg must be HierarchicalLanguageModelConfig")
        if overrides is not None and not isinstance(
            overrides, HierarchicalLanguageModelConfig
        ):
            raise TypeError("overrides must be HierarchicalLanguageModelConfig or None")

    @classmethod
    def resolve_config(cls, cfg: HierarchicalLanguageModelConfig) -> ResolvedHierarchy:
        length = cls._positive_integer(cfg.sequence_length, "sequence_length")
        embedding, decoding, context_dim, max_token_bytes = (
            cls._resolve_byte_components(cfg)
        )
        backbone = cfg.backbone_config
        if not isinstance(backbone, ConfigBase):
            raise TypeError("backbone_config must supply a Transformer decoder stack")
        stack = (
            backbone.sequential_backbone_config()
            if isinstance(backbone, _SequentialBackbone)
            else backbone
        )
        if not isinstance(stack, (LayerStackConfig, RecurrentCompositionConfig)):
            raise TypeError("backbone_config must supply a Transformer decoder stack")
        cls._validate_independence(cfg)
        max_batch, rotary = cls._resolve_backbone(stack, context_dim, length)
        positions = cls._resolve_backbone_positions(
            cfg.position_config, context_dim, length, rotary
        )
        if cfg.dropout_probability is None or not 0 <= cfg.dropout_probability < 1:
            raise ValueError("dropout_probability must be in [0, 1)")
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
            dropout=cfg.dropout_probability,
        )

    @classmethod
    def _resolve_byte_components(
        cls, cfg: HierarchicalLanguageModelConfig
    ) -> tuple[
        HierarchicalByteEmbeddingConfig, HierarchicalByteDecoderConfig, int, int
    ]:
        embedding, decoding = cfg.embedding_config, cfg.decoding_config
        if not isinstance(embedding, HierarchicalByteEmbeddingConfig):
            raise TypeError("embedding_config must be HierarchicalByteEmbeddingConfig")
        if not isinstance(decoding, HierarchicalByteDecoderConfig):
            raise TypeError("decoding_config must be HierarchicalByteDecoderConfig")
        byte_dim = cls._positive_integer(
            embedding.byte_embedding_dim, "embedding_config.byte_embedding_dim"
        )
        cls._dimension(decoding, "byte_embedding_dim", byte_dim, "decoding_config")
        context_dim = cls._positive_integer(
            embedding.output_dim, "embedding_config.output_dim"
        )
        cls._dimension(decoding, "conditioning_dim", context_dim, "decoding_config")
        max_token_bytes = cls._positive_integer(
            embedding.max_token_bytes, "embedding_config.max_token_bytes"
        )
        if max_token_bytes != decoding.max_token_bytes:
            raise ValueError("encoder and decoder max_token_bytes must agree")
        return embedding, decoding, context_dim, max_token_bytes

    @classmethod
    def _resolve_backbone(
        cls,
        stack: LayerStackConfig | RecurrentCompositionConfig,
        context_dim: int,
        length: int,
    ) -> tuple[int, bool]:
        for dimension in ("input_dim", "output_dim"):
            cls._dimension(stack, dimension, context_dim, "backbone_config")
        batch_bounds: list[int] = []
        all_rotary = True
        for layer in TransformerStackView(stack).layers():
            if not isinstance(layer, TransformerDecoderLayerConfig):
                raise ValueError("backbone_config requires causal self-attention")
            if layer.cross_attention_config is not None:
                raise ValueError("backbone cross-attention is not supported")
            cls._dimension(layer, "embedding_dim", context_dim, "backbone_config")
            attention = layer.self_attention_config
            if not isinstance(
                attention,
                (
                    SelfAttentionConfig,
                    SparseTopKAttentionConfig,
                    SoftMixtureAttentionConfig,
                ),
            ):
                raise ValueError(
                    "backbone_config requires batch-first causal self-attention"
                )
            batch_bounds.append(
                cls._resolve_backbone_attention(attention, context_dim, length)
            )
            all_rotary = (
                all_rotary
                and isinstance(attention, SelfAttentionConfig)
                and attention.rotary_base is not None
            )
        if not batch_bounds:
            raise ValueError("backbone_config requires causal self-attention")
        return min(batch_bounds), all_rotary

    @classmethod
    def _resolve_backbone_attention(
        cls, attention: MultiHeadAttentionConfig, context_dim: int, length: int
    ) -> int:
        path = "backbone_config.self_attention_config"
        if (
            attention.batch_first_flag is not True
            or attention.causal_attention_mask_flag is not True
        ):
            raise ValueError(f"{path} requires batch-first causal self-attention")
        cls._dimension(attention, "embedding_dim", context_dim, path)
        batch_size = cls._positive_integer(attention.batch_size, f"{path}.batch_size")
        cls._positive_integer(attention.num_heads, f"{path}.num_heads")
        for dimension in ("source_sequence_length", "target_sequence_length"):
            limit = cls._positive_integer(
                getattr(attention, dimension), f"{path}.{dimension}"
            )
            if limit < length:
                raise ValueError(f"{path}.{dimension} must cover sequence_length")
        cls.TOPOLOGY_VALIDATOR.validate_attention_geometry(attention)
        return batch_size

    @classmethod
    def _resolve_backbone_positions(
        cls, positions: ConfigBase | None, context_dim: int, length: int, rotary: bool
    ) -> (
        TextLearnedPositionalEmbeddingConfig
        | TextSinusoidalPositionalEmbeddingConfig
        | None
    ):
        if positions is None:
            if rotary:
                return None
            raise TypeError(
                "position_config may be None only with rotary backbone attention"
            )
        if not isinstance(
            positions,
            (
                TextLearnedPositionalEmbeddingConfig,
                TextSinusoidalPositionalEmbeddingConfig,
            ),
        ):
            raise TypeError("position_config must supply text positions")
        cls._dimension(positions, "embedding_dim", context_dim, "position_config")
        count = cls._positive_integer(
            positions.num_embeddings, "position_config.num_embeddings"
        )
        if count < length:
            raise ValueError("position_config must cover all real backbone positions")
        return positions

    @classmethod
    def _normalization(
        cls, config: ConfigBase | None, context_dim: int, path: str
    ) -> LayerConfig | None:
        if config is None:
            return None
        if not isinstance(config, LayerConfig):
            raise TypeError(f"{path} must be a LayerConfig or None")
        cls._dimension(config, "input_dim", context_dim, path)
        cls._dimension(config, "output_dim", context_dim, path)
        return config

    @classmethod
    def __config_items(
        cls, config: object, path: str
    ) -> Iterator[tuple[str, ConfigBase]]:
        if isinstance(config, ConfigBase):
            yield path, config
            for field in fields(config):
                yield from cls.__config_items(
                    getattr(config, field.name), f"{path}.{field.name}"
                )

    @classmethod
    def _validate_independence(cls, cfg: HierarchicalLanguageModelConfig) -> None:
        for path, child in cls.__config_items(cfg, "hierarchical"):
            for name in (
                "memory_config",
                "shared_memory_config",
                "context_config",
                "grouping_config",
                "token_sampler_config",
            ):
                if getattr(child, name, None) is not None:
                    raise ValueError(
                        f"{path}.{name} must be None to preserve independent causal tokens"
                    )
            if getattr(child, "capacity_factor", 0.0) != 0.0:
                raise ValueError(
                    f"{path}.capacity_factor must be 0.0 to disable batch-dependent dropping"
                )
            if isinstance(child, RecurrentCompositionConfig):
                if getattr(child, "sampler_config", None) is not None:
                    raise ValueError(f"{path}.sampler_config must be None")

    @staticmethod
    def _positive_integer(value: object, path: str) -> int:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path} must be a supplied positive integer")
        return value

    @staticmethod
    def _dimension(config: ConfigBase, name: str, expected: int, path: str) -> None:
        value = getattr(config, name)
        if value is None:
            setattr(config, name, expected)
        elif type(value) is not int or value != expected:
            raise ValueError(f"{path}.{name} must equal {expected}, received {value}")
