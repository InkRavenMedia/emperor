from collections.abc import Iterator
from dataclasses import fields
from typing import cast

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
from emperor.transformer._validation.topology import TransformerTopologyValidator

from ._config import HierarchicalLanguageModelConfig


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
    def validate_independence(cls, cfg: HierarchicalLanguageModelConfig) -> None:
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
    def validate_positive_integer(value: object, path: str) -> None:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path} must be a supplied positive integer")

    @staticmethod
    def validate_dimension(value: object, name: str, expected: int, path: str) -> None:
        if type(value) is not int or value != expected:
            raise ValueError(f"{path}.{name} must equal {expected}, received {value}")

    @staticmethod
    def validate_backbone_config(backbone: object) -> None:
        if not isinstance(backbone, ConfigBase):
            raise TypeError("backbone_config must supply a Transformer decoder stack")

    @staticmethod
    def validate_decoder_stack(stack: object) -> None:
        if not isinstance(stack, (LayerStackConfig, RecurrentCompositionConfig)):
            raise TypeError("backbone_config must supply a Transformer decoder stack")

    @staticmethod
    def validate_dropout_probability(probability: float | None) -> None:
        if probability is None or not 0 <= probability < 1:
            raise ValueError("dropout_probability must be in [0, 1)")

    @staticmethod
    def validate_byte_component_types(embedding: object, decoding: object) -> None:
        if not isinstance(embedding, HierarchicalByteEmbeddingConfig):
            raise TypeError("embedding_config must be HierarchicalByteEmbeddingConfig")
        if not isinstance(decoding, HierarchicalByteDecoderConfig):
            raise TypeError("decoding_config must be HierarchicalByteDecoderConfig")

    @staticmethod
    def validate_token_byte_limits(
        max_token_bytes: int, decoding: HierarchicalByteDecoderConfig
    ) -> None:
        if max_token_bytes != decoding.max_token_bytes:
            raise ValueError("encoder and decoder max_token_bytes must agree")

    @staticmethod
    def validate_causal_decoder_layer(layer: object) -> None:
        if not isinstance(layer, TransformerDecoderLayerConfig):
            raise ValueError("backbone_config requires causal self-attention")
        if layer.cross_attention_config is not None:
            raise ValueError("backbone cross-attention is not supported")

    @staticmethod
    def validate_backbone_attention_type(attention: object) -> None:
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

    @staticmethod
    def validate_backbone_attention_present(batch_bounds: list[int]) -> None:
        if not batch_bounds:
            raise ValueError("backbone_config requires causal self-attention")

    @staticmethod
    def validate_causal_batch_first_attention(
        attention: MultiHeadAttentionConfig, path: str
    ) -> None:
        if (
            attention.batch_first_flag is not True
            or attention.causal_attention_mask_flag is not True
        ):
            raise ValueError(f"{path} requires batch-first causal self-attention")

    @classmethod
    def validate_attention_capacity(
        cls, attention: MultiHeadAttentionConfig, path: str, length: int
    ) -> None:
        cls.validate_positive_integer(attention.batch_size, f"{path}.batch_size")
        cls.validate_positive_integer(attention.num_heads, f"{path}.num_heads")
        for dimension in ("source_sequence_length", "target_sequence_length"):
            limit = getattr(attention, dimension)
            cls.validate_positive_integer(limit, f"{path}.{dimension}")
            if limit < length:
                raise ValueError(f"{path}.{dimension} must cover sequence_length")
        cls.TOPOLOGY_VALIDATOR.validate_attention_geometry(attention)

    @staticmethod
    def validate_position_type(positions: object, rotary: bool) -> None:
        if positions is None:
            if rotary:
                return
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

    @classmethod
    def validate_position_capacity(cls, count: int | None, length: int) -> None:
        cls.validate_positive_integer(count, "position_config.num_embeddings")
        if cast(int, count) < length:
            raise ValueError("position_config must cover all real backbone positions")

    @staticmethod
    def validate_normalization_type(config: ConfigBase, path: str) -> None:
        if not isinstance(config, LayerConfig):
            raise TypeError(f"{path} must be a LayerConfig or None")
