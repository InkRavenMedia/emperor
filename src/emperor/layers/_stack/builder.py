from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import cast

from emperor.config import ConfigBase
from emperor.layers._composition.gate.config import ParallelGateCompositionConfig
from emperor.layers._config import LayerConfig, LayerStackConfig
from emperor.layers._layer import Layer
from emperor.layers._options import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
)
from emperor.layers._stack.topology import LayerStackTopology
from emperor.layers._stack.validation import LayerStackValidator


class LayerStackBuilder:
    VALIDATOR = LayerStackValidator

    def __init__(
        self,
        cfg: LayerStackConfig,
        supports_rectangular_gate: bool,
    ) -> None:
        self.cfg = cfg
        self.layer_config = cast(LayerConfig, self.cfg.layer_config)
        self.apply_output_postprocessing_flag = (
            self.cfg.apply_output_postprocessing_flag
        )
        self.last_layer_bias_option = self.cfg.last_layer_bias_option

        self.supports_rectangular_gate = supports_rectangular_gate
        gate = self.cfg.shared_gate_config or self.layer_config.gate_config
        self.parallel_gate = (
            gate if isinstance(gate, ParallelGateCompositionConfig) else None
        )
        self.topology = LayerStackTopology(cfg)
        self.gated_indices = (
            self.topology.gate_indices(self.parallel_gate)
            if self.parallel_gate is not None
            else range(0)
        )

    def build_layer_stack(
        self,
        dimensions: Sequence[tuple[int, int]],
    ) -> list[Layer]:
        layers: list[Layer] = []
        layer_count = len(dimensions)
        for layer_number, (input_dim, output_dim) in enumerate(dimensions, start=1):
            is_last_layer = layer_number == layer_count
            stack_layer = self.__build_layer(
                input_dim,
                output_dim,
                is_last_layer=is_last_layer,
                gate_selected=layer_number - 1 in self.gated_indices,
            )
            layers.append(stack_layer)
        return layers

    def __build_layer(
        self,
        input_dim: int,
        output_dim: int,
        is_last_layer: bool = False,
        gate_selected: bool = False,
    ) -> Layer:
        has_stable_dimension = input_dim == output_dim
        resolved_layer_config = self.__resolve_layer_config(
            input_dim, output_dim, is_last_layer, gate_selected
        )
        self.__apply_compatibility_overrides(
            resolved_layer_config, is_last_layer, has_stable_dimension
        )
        layer = cast(Layer, resolved_layer_config.build())
        if gate_selected and self.parallel_gate is not None:
            gate = layer.pipeline.postprocessing.gate
            if gate is not None:
                gate.placement = self.topology.gate_placement(self.parallel_gate)
        if is_last_layer:
            layer._mark_as_last_layer()  # pyright: ignore[reportPrivateUsage]
        return layer

    def __resolve_layer_config(
        self,
        input_dim: int,
        output_dim: int,
        is_last_layer: bool,
        gate_selected: bool,
    ) -> LayerConfig:
        layer_template = self.layer_config
        if self.parallel_gate is not None:
            layer_template = layer_template.resolved_for_gate(
                self.parallel_gate, selected=gate_selected
            )
        dimension_overrides = type(layer_template)(
            input_dim=input_dim, output_dim=output_dim
        )
        if is_last_layer:
            output_layer_overrides = self.__resolve_output_layer_overrides()
            dimension_overrides = self.__override_config(
                dimension_overrides, output_layer_overrides
            )
        resolved = self.__override_config(layer_template, dimension_overrides)
        if isinstance(resolved.gate_config, ParallelGateCompositionConfig):
            if gate_selected:
                resolved.gate_config.placement = None
            else:
                resolved.gate_config = None
        return resolved

    def __resolve_output_layer_overrides(self) -> LayerConfig | None:
        if self.apply_output_postprocessing_flag:
            return self.__resolve_last_layer_bias_override()
        postprocessing_overrides = LayerConfig(
            activation=ActivationOptions.DISABLED,
            dropout_probability=0.0,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
        ).use_gate_defaults()
        return self.__override_config(
            postprocessing_overrides, self.__resolve_last_layer_bias_override()
        )

    def __resolve_last_layer_bias_override(self) -> LayerConfig | None:
        if self.last_layer_bias_option == LastLayerBiasOptions.DEFAULT:
            return None
        if not hasattr(self.layer_config.layer_model_config, "bias_flag"):
            return None

        last_layer_model_config = deepcopy(self.layer_config.layer_model_config)
        if self.last_layer_bias_option == LastLayerBiasOptions.DISABLED:
            self.__clear_inherited_dynamic_bias(last_layer_model_config)
            last_layer_model_config.bias_flag = False
        else:
            self.VALIDATOR.validate_enabled_bias_override(self.last_layer_bias_option)
            last_layer_model_config.bias_flag = True
        return LayerConfig(
            layer_model_config=cast(ConfigBase, last_layer_model_config),
        )

    @staticmethod
    def __clear_inherited_dynamic_bias(model_config: ConfigBase) -> None:
        if model_config.get("bias_flag") is not True:
            return
        augmentation = model_config.get("adaptive_augmentation_config")
        if augmentation is not None:
            augmentation.bias_config = None

    def __apply_compatibility_overrides(
        self,
        resolved_layer_config: LayerConfig,
        is_last_layer: bool,
        has_stable_dimension: bool,
    ) -> None:
        skip_output_postprocessing = (
            is_last_layer and not self.apply_output_postprocessing_flag
        )
        if skip_output_postprocessing or not has_stable_dimension:
            resolved_layer_config.residual_config = None
        if (
            not has_stable_dimension
            and not self.supports_rectangular_gate
            and self.parallel_gate is None
        ):
            resolved_layer_config.gate_config = None

    @staticmethod
    def __override_config(
        config: LayerConfig,
        overrides: LayerConfig | None = None,
    ) -> LayerConfig:
        if overrides is None:
            return config
        overridden_config = deepcopy(config)
        return overridden_config.update(overrides)
