from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters._grouping.config import (
    GroupingConfig,
    MeanGroupingConfig,
)
from emperor.augmentations.adaptive_parameters._grouping.options import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
)
from emperor.config import ConfigBase, optional_field
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._biases.config import (
        DynamicBiasConfig,
    )
    from emperor.augmentations.adaptive_parameters._diagonals.config import (
        DynamicDiagonalConfig,
    )
    from emperor.augmentations.adaptive_parameters._masks.config import AxisMaskConfig
    from emperor.augmentations.adaptive_parameters._weights.config import (
        DynamicWeightConfig,
    )
    from emperor.layers import LayerStackConfig


@dataclass
class AdaptiveParameterAugmentationConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    diagonal_config: "DynamicDiagonalConfig | None" = optional_field(
        "Optional dynamic diagonal adjustment."
    )
    weight_config: "DynamicWeightConfig | None" = optional_field(
        "Optional dynamic weight adjustment."
    )
    bias_config: "DynamicBiasConfig | None" = optional_field(
        "Optional dynamic bias adjustment."
    )
    mask_config: "AxisMaskConfig | None" = optional_field(
        "Optional dynamic weight mask."
    )
    model_config: "LayerStackConfig | None" = optional_field(
        "Internal generator network config."
    )
    grouping_config: GroupingConfig | None = optional_field(
        "Optional all-valid grouping and fixed sequence-layout contract. None "
        "preserves per-row generation; in a partial override it means inherit."
    )

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._augmentation import (
            AdaptiveParameterAugmentation,
        )

        return AdaptiveParameterAugmentation


@dataclass
class AdaptiveLinearLayerConfig(LinearLayerConfig):
    adaptive_augmentation_config: AdaptiveParameterAugmentationConfig | None = (
        optional_field("Optional input-dependent parameter augmentation.")
    )

    def share_across_channels(self, channels: int) -> None:
        """Bind one generation context to each image in a batch-first channel layout."""
        augmentation = self.adaptive_augmentation_config
        if augmentation is None or not any(
            (
                augmentation.weight_config,
                augmentation.bias_config,
                augmentation.diagonal_config,
                augmentation.mask_config,
            )
        ):
            raise ValueError("Channel sharing requires adaptive parameter generation.")
        if augmentation.grouping_config is not None:
            raise ValueError(
                "Channel sharing conflicts with an explicit grouping_config."
            )
        augmentation.grouping_config = MeanGroupingConfig(
            scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
            group_count=1,
            sequence_length=channels,
        )

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._linear_adapter import (
            AdaptiveLinearLayer,
        )

        return AdaptiveLinearLayer
