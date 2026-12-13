from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit

if TYPE_CHECKING:
    from emperor.attention._memory.config import AttentionSourceMemoryConfig
    from emperor.attention._runtime import MultiHeadAttentionInputs
    from emperor.config import ConfigBase


class AttentionSourceMemoryValidator:
    @classmethod
    def validate_config(cls, cfg: "AttentionSourceMemoryConfig") -> None:
        cls.validate_config_type(cfg)
        if type(cfg.embedding_dim) is not int or cfg.embedding_dim <= 0:
            raise ValueError(
                "Attention source memory embedding_dim must be a positive integer."
            )

    @staticmethod
    def validate_config_type(config: object) -> None:
        from emperor.attention._memory.config import AttentionSourceMemoryConfig

        if config is None:
            raise ValueError(
                "Attention source memory requires source_memory_config with chunk_size grouping."
            )
        if not isinstance(config, AttentionSourceMemoryConfig):
            raise TypeError(
                "source_memory_config must be an AttentionSourceMemoryConfig."
            )

    @staticmethod
    def validate_projection_widths(
        embedding_dim: int, key_projection_dim: int, value_projection_dim: int
    ) -> None:
        if len({embedding_dim, key_projection_dim, value_projection_dim}) != 1:
            raise ValueError(
                "Attention source memory requires equal input, key and value widths."
            )

    @classmethod
    def validate_context_config(cls, config: object) -> None:
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterGroupingScopeOptions,
            GroupingConfig,
        )

        cls.validate_config_type(config)
        grouping_config = cast("AttentionSourceMemoryConfig", config).grouping_config
        if not isinstance(grouping_config, GroupingConfig):
            raise TypeError("Attention memory requires a concrete grouping_config.")
        if grouping_config.group_count is not None:
            raise ValueError(
                "Attention memory supports chunk_size only, not group_count."
            )
        if (
            type(grouping_config.chunk_size) is not int
            or grouping_config.chunk_size <= 0
        ):
            raise ValueError(
                "Attention source memory chunk_size must be a positive integer."
            )
        if grouping_config.scope not in (
            None,
            AdaptiveParameterGroupingScopeOptions.SEQUENCE,
        ):
            raise ValueError("Attention memory grouping must use SEQUENCE scope.")
        cls.validate_context_model(getattr(grouping_config, "model_config", None))

    @classmethod
    def validate_source_memory_config(cls, config: object) -> None:
        cls.validate_context_config(config)
        generator = cast("AttentionSourceMemoryConfig", config).model_config
        if generator is not None:
            cls.validate_generator_config(generator)

    @staticmethod
    def validate_context_model(config: "ConfigBase | None") -> None:
        """Scorers and generators must keep context rows independent."""
        from emperor.attention import MixerAttentionConfig, MultiHeadAttentionConfig
        from emperor.experts import MixtureOfExpertsConfig
        from emperor.layers import (
            LayerConfig,
            LayerStackConfig,
            RecurrentCompositionConfig,
        )
        from emperor.linears import LinearLayerConfig

        if config is not None and not isinstance(
            config,
            (
                LinearLayerConfig,
                LayerConfig,
                LayerStackConfig,
                RecurrentCompositionConfig,
            ),
        ):
            raise ValueError(
                "Attention memory models must preserve independent rows; use a linear, layer, layer-stack, or recurrent-layer configuration."
            )
        if any(
            AdaptiveGroupingTraversal(
                config, root="source_memory.model_config"
            ).configs()
        ):
            raise ValueError(
                "Attention memory models require independent rows; adaptive parameter grouping is unsupported inside their generators or scorers."
            )
        for visit in ConfigurationVisit.walk(config, "source_memory.model_config"):
            if isinstance(
                visit.config,
                (
                    MultiHeadAttentionConfig,
                    MixerAttentionConfig,
                    MixtureOfExpertsConfig,
                ),
            ):
                raise ValueError(
                    "Attention memory generators and grouping models must preserve independent rows; attention and expert routing can mix contexts."
                )

    @classmethod
    def validate_generator_config(cls, config: object) -> None:
        from emperor.config import ConfigBase

        if not isinstance(config, ConfigBase):
            raise TypeError("Attention memory model_config must be a ConfigBase.")
        cls.validate_context_model(config)

    @staticmethod
    def validate_generator_output(
        memory_embeddings: Tensor, generator_inputs: Tensor
    ) -> None:
        if memory_embeddings.shape != generator_inputs.shape:
            raise ValueError(
                "Attention memory generator must preserve row count and embedding width."
            )

    @staticmethod
    def validate_inputs(inputs: "MultiHeadAttentionInputs") -> None:
        if inputs.static_key is not None or inputs.static_value is not None:
            raise ValueError(
                "Attention source memory does not support static key/value inputs."
            )
        if inputs.query is not inputs.key or inputs.key is not inputs.value:
            raise ValueError(
                "Attention source memory requires self-attention over the same input tensor."
            )

    @staticmethod
    def validate_projected_output(
        memory: object, key_projection: Tensor, *, memory_length: int
    ) -> None:
        expected = (memory_length, *key_projection.shape[1:])
        if not isinstance(memory, Tensor) or tuple(memory.shape) != expected:
            raise ValueError(
                "Attention source memory projection must match the chunk count, "
                "batch size, key/value expert count and feature width."
            )
