"""Estimate owned compression projections before constructing a model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from model_runtime.inspection.errors import InspectionError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.compression import CompressionConfig
    from emperor.config import ConfigBase, ModelConfig
    from model_runtime.packages import InspectionConstructionLimits


@dataclass(frozen=True)
class CompressionEstimate:
    limits: InspectionConstructionLimits
    adaptive_cost: Callable[[AdaptiveParameterAugmentationConfig, int, int], int]
    config_sizes: Callable[[ConfigBase], Iterator[tuple[str, int]]]

    def total(self, config: ModelConfig | None, sites: int) -> int:
        if config is None or config.experiment_config is None:
            return 0
        experiment = config.experiment_config
        width = config.hidden_dim or 1
        total = 0
        for field in (
            "model_config",
            "encoder_config",
            "decoder_config",
            "neuron_cluster_config",
        ):
            stage = getattr(experiment, field, None)
            if stage is None:
                continue
            cluster = getattr(stage, "cluster_config", stage)
            neuron = getattr(cluster, "neuron_config", None)
            if neuron is None:
                total += self._block(stage, width)
                continue
            model = neuron.nucleus_config.model_config
            outer = self._boundary(neuron.sequence_compression_config, width, model)
            total += sites * (
                outer + self._block(getattr(model, "model_config", model), width)
            )
        return total

    def _block(self, block: ConfigBase, width: int) -> int:
        from emperor.compression import CompressionAxisOptions
        from emperor.layers import RecurrentCompositionConfig

        if isinstance(block, RecurrentCompositionConfig):
            # Each clock owns its transition. The step owns just one compressor.
            return self._boundary(block.compression_config, width, block) + sum(
                self._block(child, width) for child in block.transition_configs()
            )
        stack = getattr(block, "stack_config", block)
        spec = getattr(stack, "compression_config", None)
        estimate = self._boundary(spec, width)
        if spec is not None and spec.axis is CompressionAxisOptions.FEATURE:
            width = spec.max_slots
        layer = getattr(stack, "layer_config", None)
        if layer is not None:
            estimate += self._layer_count(stack) * self._boundary(
                layer.compression_config, width
            )
        return estimate

    @staticmethod
    def _layer_count(stack: ConfigBase) -> int:
        from emperor.layers import MirroredLayerStackConfig

        depth = getattr(stack, "num_layers", None) or 1
        return 2 * depth if isinstance(stack, MirroredLayerStackConfig) else depth

    def _boundary(
        self,
        spec: CompressionConfig | None,
        width: int,
        owner: ConfigBase | None = None,
    ) -> int:
        if spec is None:
            return 0
        from emperor.compression import (
            CompressionAxisOptions,
            CompressionOptions,
            RestorationOptions,
        )
        from emperor.layers import LayerConfig

        for name, value in self.config_sizes(spec):
            limit = self.limits.maximum_for(name)
            if limit is not None and value > limit:
                raise InspectionError(
                    f"Compression field '{name}' exceeds the Inspection maximum of {limit}."
                )
        slots = spec.max_slots or 1
        length = spec.sequence_length or width
        token_mixer = spec.option is CompressionOptions.TOKEN_MIXER
        if token_mixer:
            estimate = self._model(spec.compression_model_config, length, slots)
        else:
            scorer = spec.scorer_config
            if scorer is None and owner is not None:
                scorer = LayerConfig.find_processing_linear_template(owner)
            inputs = 1 if spec.axis is CompressionAxisOptions.FEATURE else width
            estimate = self._model(scorer, inputs, slots)

        if spec.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            if spec.sequence_length is None or spec.sequence_length < slots:
                raise InspectionError(
                    "PRESERVE_AND_APPEND needs a fixed sequence length at least as large as max_slots."
                )
            generated = spec.sequence_length - slots
            if generated:
                estimate += self._model(spec.generator_model_config, slots, generated)
                estimate += int(bool(spec.generator_gate_flag))
        elif token_mixer:
            estimate += self._model(spec.decompression_model_config, slots, length)
        return estimate

    def _model(self, model: ConfigBase | None, inputs: int, outputs: int) -> int:
        from emperor.experts import MixtureOfExpertsConfig, MixtureOfExpertsModelConfig
        from emperor.layers import (
            LayerConfig,
            LayerStackConfig,
            RecurrentCompositionConfig,
        )

        if isinstance(model, RecurrentCompositionConfig):
            return sum(
                self._model(child, inputs, outputs)
                for child in model.transition_configs()
            )
        if isinstance(model, MixtureOfExpertsModelConfig):
            return self._model(model.stack_config, inputs, outputs)
        if isinstance(model, LayerStackConfig):
            depth = self._layer_count(model)
            if depth > 1:
                hidden = model.hidden_dim or inputs
                layer = model.layer_config
                return (
                    self._model(layer, inputs, hidden)
                    + (depth - 2) * self._model(layer, hidden, hidden)
                    + self._model(layer, hidden, outputs)
                )
            model = model.layer_config
        if isinstance(model, LayerConfig):
            model = model.layer_model_config
        if isinstance(model, MixtureOfExpertsConfig):
            count = model.num_experts or 1
            return count * (
                self._model(model.expert_model_config, inputs, outputs) + inputs + 1
            )
        estimate = (inputs + int(bool(getattr(model, "bias_flag", True)))) * outputs
        augmentation = getattr(model, "adaptive_augmentation_config", None)
        if augmentation is not None:
            estimate += self.adaptive_cost(augmentation, inputs, outputs)
        return estimate
