from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from emperor.augmentations.adaptive_parameters._grouping.config import (
    GroupingConfig,
    MeanGroupingConfig,
)
from emperor.augmentations.adaptive_parameters._grouping.options import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
)
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveLinearValidator,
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

    def hidden_generator_shapes(
        self, input_dim: int, output_dim: int
    ) -> Iterator[tuple[str, "LayerStackConfig", tuple[int, ...]]]:
        """Resolve the output widths of each active hidden-only generator."""
        from emperor.augmentations.adaptive_parameters._biases.config import (
            AffineTransformDynamicBiasConfig,
            MatrixBiasMixtureConfig,
            WeightedBankDynamicBiasConfig,
        )
        from emperor.augmentations.adaptive_parameters._masks.config import (
            BroadcastSumMaskConfig,
            DiagonalAxisMaskConfig,
            OuterProductMaskConfig,
            PerAxisScoreMaskConfig,
            TopSliceAxisMaskConfig,
            WeightInformedScoreAxisMaskConfig,
        )
        from emperor.augmentations.adaptive_parameters._masks.options import (
            MaskDimensionOptions,
        )

        bias = self.bias_config
        if bias is not None:
            width = output_dim
            if isinstance(bias, AffineTransformDynamicBiasConfig):
                width = 2
            elif isinstance(bias, WeightedBankDynamicBiasConfig):
                assert bias.bank_expansion_factor is not None
                width = bias.bank_expansion_factor.value
            elif isinstance(bias, MatrixBiasMixtureConfig):
                width = cast(int, bias.num_experts)
            generator = bias.model_config or self.model_config
            assert generator is not None
            yield "bias_config", generator, (width,)

        if self.diagonal_config is not None:
            generator = self.diagonal_config.model_config or self.model_config
            assert generator is not None
            yield "diagonal_config", generator, (min(input_dim, output_dim),)

        mask = self.mask_config
        if mask is None:
            return
        generator = mask.model_config or self.model_config
        assert generator is not None
        widths: tuple[int, ...]
        if isinstance(mask, (OuterProductMaskConfig, BroadcastSumMaskConfig)):
            widths = (
                (input_dim,) if input_dim == output_dim else (input_dim, output_dim)
            )
        elif isinstance(mask, DiagonalAxisMaskConfig):
            widths = (1,)
        else:
            assert isinstance(
                mask,
                (
                    PerAxisScoreMaskConfig,
                    TopSliceAxisMaskConfig,
                    WeightInformedScoreAxisMaskConfig,
                ),
            )
            rows = mask.mask_dimension_option is MaskDimensionOptions.ROW
            # A weight-informed scorer reads the opposite axis to score the target.
            if isinstance(mask, WeightInformedScoreAxisMaskConfig):
                rows = not rows
            widths = (input_dim if rows else output_dim,)
        yield "mask_config", generator, widths

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._augmentation import (
            AdaptiveParameterAugmentation,
        )

        return AdaptiveParameterAugmentation


@dataclass
class AdaptiveLinearLayerConfig(LinearLayerConfig):
    VALIDATOR = AdaptiveLinearValidator
    requires_row_input = True

    adaptive_augmentation_config: AdaptiveParameterAugmentationConfig | None = (
        optional_field("Optional input-dependent parameter augmentation.")
    )

    def share_across_channels(self, channels: int) -> None:
        augmentation = self.adaptive_augmentation_config
        self.VALIDATOR.validate_channel_sharing(augmentation)
        augmentation = cast(AdaptiveParameterAugmentationConfig, augmentation)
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
