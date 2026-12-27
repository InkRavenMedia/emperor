from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from emperor.config import ConfigBase, optional_field

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import GroupingConfig
    from emperor.memory import SourceMemoryInterface


@dataclass
class AttentionSourceMemoryConfig(ConfigBase):
    model_config: ConfigBase | None = optional_field(
        "Independent row-preserving memory generator. Defaults to a learned linear projection."
    )
    grouping_config: "GroupingConfig | None" = optional_field(
        "Per-sequence chunk_size grouping; generate one memory embedding per reduced chunk. Runtime inputs determine layout and length."
    )
    embedding_dim: int | None = optional_field(
        "Memory input and output width; inferred by the attention projector."
    )

    def context_grouping(self, embedding_dim: int) -> "GroupingConfig":
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterGroupingScopeOptions,
            AdaptiveParameterInputOrderOptions,
            AttentionGroupingConfig,
            GroupingConfig,
            MeanStdGroupingConfig,
        )
        from emperor.layers import (
            ActivationOptions,
            LayerConfig,
            LayerNormPositionOptions,
        )
        from emperor.linears import LinearLayerConfig

        grouping = cast(GroupingConfig, self.grouping_config)
        if isinstance(
            grouping, (AttentionGroupingConfig, MeanStdGroupingConfig)
        ) and isinstance(grouping.model_config, LinearLayerConfig):
            # A learned grouper passes LayerState. Lift a bare tensor
            # projection into a layer with no postprocessing.
            grouping = replace(
                grouping,
                model_config=LayerConfig(
                    activation=ActivationOptions.DISABLED,
                    dropout_probability=0.0,
                    layer_norm_position=LayerNormPositionOptions.DISABLED,
                    layer_model_config=grouping.model_config,
                ),
            )
        return replace(
            grouping,
            scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            sequence_length=1,
            input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
            feature_dim=embedding_dim,
        )

    def source_memory_length(self, sequence_length: int) -> int:
        grouping = cast("GroupingConfig", self.grouping_config)
        chunk_size = cast(int, grouping.chunk_size)
        return (sequence_length + chunk_size - 1) // chunk_size

    def build_source_memory(self, embedding_dim: int) -> "SourceMemoryInterface":
        overrides = type(self)(embedding_dim=embedding_dim)
        return cast("SourceMemoryInterface", self.build(overrides=overrides))

    def _registry_owner(self) -> type:
        from emperor.attention._memory.model import AttentionSourceMemory

        return AttentionSourceMemory
