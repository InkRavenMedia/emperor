from dataclasses import replace

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    GroupingConfig,
)
from emperor.config import BaseOptions
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    LayerStackConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig


class ImageHeadResidualOptions(BaseOptions):
    DISABLED = 1
    ADDITIVE = 2
    WEIGHTED = 3


class ImageHeadBiasOptions(BaseOptions):
    DISABLED = 1
    STATIC = 2
    GENERATED = 3


class ImageHeadOptions(BaseOptions):
    LINEAR = 1
    ADAPTIVE_LINEAR = 2

    def build_projection(
        self,
        linear: LinearLayerConfig,
        adaptive: AdaptiveParameterAugmentationConfig | None,
        *,
        bias_option: ImageHeadBiasOptions | None = None,
        reconstruction_rows_per_image: int | None = None,
    ) -> LinearLayerConfig:
        """Use native linear configs and bind their geometry to the task readout."""
        if self is ImageHeadOptions.LINEAR:
            return linear
        if adaptive is None:
            raise ValueError(
                "An adaptive image head requires an adaptive configuration."
            )

        has_adaptive_bias = adaptive.bias_config is not None
        if bias_option is ImageHeadBiasOptions.GENERATED and not has_adaptive_bias:
            raise ValueError(
                "GENERATED requires a bias_config in the adaptive head configuration."
            )
        if has_adaptive_bias and bias_option in (
            ImageHeadBiasOptions.DISABLED,
            ImageHeadBiasOptions.STATIC,
        ):
            raise ValueError(
                "Remove bias_config to select DISABLED or STATIC head bias."
            )
        bias_flag = (
            has_adaptive_bias
            or bias_option is ImageHeadBiasOptions.STATIC
            or bool(linear.bias_flag)
        ) and bias_option is not ImageHeadBiasOptions.DISABLED

        grouping = adaptive.grouping_config
        if grouping is not None:
            grouping = self.__bind_grouping(grouping, reconstruction_rows_per_image)
        return AdaptiveLinearLayerConfig(
            input_dim=linear.input_dim,
            output_dim=linear.output_dim,
            bias_flag=bias_flag,
            adaptive_augmentation_config=replace(
                adaptive,
                input_dim=linear.input_dim,
                output_dim=linear.output_dim,
                grouping_config=grouping,
            ),
        )

    @staticmethod
    def __bind_grouping(
        grouping: GroupingConfig, reconstruction_rows_per_image: int | None
    ) -> GroupingConfig:
        scope = grouping.scope
        if scope is None:
            scope = (
                AdaptiveParameterGroupingScopeOptions.ROWS
                if reconstruction_rows_per_image is None
                else AdaptiveParameterGroupingScopeOptions.SEQUENCE
            )
        if scope is AdaptiveParameterGroupingScopeOptions.ROWS:
            if reconstruction_rows_per_image is not None:
                raise ValueError(
                    "Reconstruction head grouping requires SEQUENCE scope per image."
                )
            return replace(grouping, scope=scope)

        sequence_length = (
            reconstruction_rows_per_image
            if reconstruction_rows_per_image is not None
            else 1
        )
        input_order = AdaptiveParameterInputOrderOptions.BATCH_FIRST
        if grouping.sequence_length not in (None, sequence_length):
            raise ValueError(f"Head grouping uses {sequence_length} rows per image.")
        if grouping.input_order not in (None, input_order):
            raise ValueError(
                "Image head SEQUENCE grouping requires BATCH_FIRST input order."
            )
        return replace(
            grouping,
            scope=scope,
            sequence_length=sequence_length,
            input_order=input_order,
        )

    @staticmethod
    def configure_generator(
        template: LayerStackConfig,
        *,
        depth: int | None = None,
        residual_option: ImageHeadResidualOptions | None = None,
    ) -> LayerStackConfig:
        layer = template.layer_config
        if residual_option is not None:
            residual = None
            if residual_option is ImageHeadResidualOptions.ADDITIVE:
                residual = AdditiveResidualConfig()
            elif residual_option is ImageHeadResidualOptions.WEIGHTED:
                residual = WeightedResidualConfig(
                    coefficient_activation=ActivationOptions.SIGMOID
                )
            layer = replace(layer, residual_config=residual)
        return replace(
            template,
            layer_config=layer,
            num_layers=template.num_layers if depth is None else depth,
        )
