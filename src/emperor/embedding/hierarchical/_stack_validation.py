from __future__ import annotations

from typing import cast

from emperor.config import ConfigBase
from emperor.embedding.absolute import (
    TextLearnedPositionalEmbeddingConfig,
    TextSinusoidalPositionalEmbeddingConfig,
)
from emperor.experts import (
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
)
from emperor.layers import LayerConfig, LayerStackConfig, RecurrentCompositionConfig

from ._config_tree import ByteConfigTree


class ByteStackValidator:
    POSITION_TYPE_ERROR: str
    POSITION_PADDING_ERROR: str

    @staticmethod
    def validate_positive_integer(value: object, path: str) -> None:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{path} must be a supplied positive integer")

    @staticmethod
    def validate_dimension_field(config: object, name: str, path: str) -> None:
        if not hasattr(config, name):
            raise TypeError(f"{path} must declare {name}")

    @staticmethod
    def validate_dimension_value(
        value: object, name: str, expected: int | None, path: str
    ) -> None:
        if type(value) is not int or value != expected:
            raise ValueError(f"{path}.{name} must equal {expected}, received {value}")

    @staticmethod
    def validate_rotary_positions(stack: ConfigBase | None, role: str) -> None:
        attentions = [
            child
            for _, child in ByteConfigTree(stack, role).items()
            if hasattr(child, "batch_first_flag")
        ]
        if not attentions or not all(
            getattr(child, "rotary_base", None) is not None for child in attentions
        ):
            raise TypeError(
                "byte_position_config may be None only with rotary byte attention"
            )

    @classmethod
    def validate_position_type(cls, position: object) -> None:
        if not isinstance(
            position,
            (
                TextLearnedPositionalEmbeddingConfig,
                TextSinusoidalPositionalEmbeddingConfig,
            ),
        ):
            raise TypeError(cls.POSITION_TYPE_ERROR)

    @classmethod
    def validate_position_capacity(
        cls, position: ConfigBase, max_token_bytes: int | None
    ) -> None:
        positions = cast(
            "TextLearnedPositionalEmbeddingConfig | TextSinusoidalPositionalEmbeddingConfig",
            position,
        )
        count = positions.num_embeddings
        cls.validate_positive_integer(count, "byte_position_config.num_embeddings")
        if cast(int, count) < cast(int, max_token_bytes) + 1:
            raise ValueError(
                "byte_position_config.num_embeddings must cover max_token_bytes + 1"
            )
        if positions.padding_idx is not None:
            raise ValueError(cls.POSITION_PADDING_ERROR)

    @classmethod
    def validate_attention_capacity(
        cls, config: ConfigBase, batch_size: int, path: str, max_token_bytes: int | None
    ) -> None:
        cls.validate_positive_integer(batch_size, f"{path}.batch_size")
        required_positions = cast(int, max_token_bytes) + 1
        for dimension in ("source_sequence_length", "target_sequence_length"):
            limit = getattr(config, dimension, None)
            dimension_path = f"{path}.{dimension}"
            cls.validate_positive_integer(limit, dimension_path)
            if cast(int, limit) < required_positions:
                raise ValueError(f"{dimension_path} must cover max_token_bytes + 1")

    @staticmethod
    def validate_projection(projection: object, path: str) -> None:
        if not isinstance(
            projection,
            (
                LayerConfig,
                LayerStackConfig,
                RecurrentCompositionConfig,
                MixtureOfExpertsModelConfig,
            ),
        ) or isinstance(projection, MixtureOfExpertsLayerConfig):
            raise TypeError(
                f"{path} must build a LayerState model; wrap tensor layers in LayerConfig"
            )
        for child_path, child in ByteConfigTree(projection, path).items():
            if isinstance(child, SoftMixtureOfExpertsConfig):
                raise ValueError(
                    f"{child_path} cannot use Soft MoE on independent projection rows."
                )
