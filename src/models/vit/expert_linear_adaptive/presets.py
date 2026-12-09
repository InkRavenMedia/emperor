from collections.abc import Callable, Mapping
from typing import Any, Unpack

import models.vit.expert_linear_adaptive.config as config
from emperor.config import BaseOptions, ModelConfig
from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MixedImagePretrainingExtended,
)
from emperor.embedding.absolute import (
    ImageSinusoidalPositionalEmbeddingConfig,
)
from emperor.experiments import ExperimentTask
from emperor.experiments._tasks import IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS
from emperor.experiments.classifier import (
    MIXED_IMAGE_HEAD_FIELDS,
    RECONSTRUCTION_HEAD_FIELDS,
)
from emperor.layers import LayerNormPositionOptions
from emperor.neuron import NeuronSequenceRoutingOptions
from model_runtime.packages import (
    ImageClassifierPresetsBase,
    PresetDefinition,
)
from model_runtime.runs import ExperimentBase
from models.vit.expert_linear_adaptive.config_builder import (
    VitExpertLinearAdaptiveConfigBuilder,
)
from models.vit.expert_linear_adaptive.experiment_config import (
    ImageClassificationReconstructionModelConfig,
)
from models.vit.expert_linear_adaptive.runtime_defaults import runtime_from_flat
from models.vit.expert_linear_adaptive.runtime_options import PresetValues


def default_patch_size_for_dataset(dataset: type) -> int:
    image_height = dataset.default_height
    if (
        image_height >= config.IMAGE_HEIGHT
        and image_height % config.IMAGE_PATCH_SIZE == 0
    ):
        return config.IMAGE_PATCH_SIZE
    for patch_size in (4, 2, 1):
        if image_height % patch_size == 0:
            return patch_size
    return 1


class ExperimentPreset(BaseOptions):
    BASELINE = 1
    POST_NORM = 2
    SINUSOIDAL = 3
    ATTENTION_BIAS = 4
    TOP1_SWITCH_AUX = 5
    LOW_RANK_EXPERT_WEIGHT = 6
    THREE_NEURON_CHAIN = 7


def _define_preset(
    *,
    description: str,
    **values: Unpack[PresetValues],
) -> PresetDefinition:
    return PresetDefinition(preset_values=values, description=description)


_PRESET_DEFINITIONS = {
    ExperimentPreset.BASELINE: _define_preset(
        description=(
            "Default config: a Vision Transformer classifier with adaptive expert "
            "linear patch embeddings, a trainable class token, learned image "
            "positions, an adaptive Mixture of Attention Heads, and a pre-norm "
            "bidirectional encoder."
        ),
    ),
    ExperimentPreset.POST_NORM: _define_preset(
        description="Default config with layer normalization after each encoder sub-block.",
        layer_norm_position=LayerNormPositionOptions.AFTER,
    ),
    ExperimentPreset.SINUSOIDAL: _define_preset(
        description="Default config with fixed sinusoidal image positional embeddings.",
        positional_embedding_option=ImageSinusoidalPositionalEmbeddingConfig,
    ),
    ExperimentPreset.ATTENTION_BIAS: _define_preset(
        description="Default config with attention projection bias and key/value bias enabled.",
        attn_bias_flag=True,
        attn_add_key_value_bias_flag=True,
    ),
    ExperimentPreset.TOP1_SWITCH_AUX: _define_preset(
        description="Default config with top-1 expert routing and switch auxiliary loss.",
        top_k=1,
        sampler_normalize_probabilities_flag=False,
        sampler_switch_loss_weight=0.1,
    ),
    ExperimentPreset.THREE_NEURON_CHAIN: _define_preset(
        description="Three sequential neurons, each with a one-layer Expert Linear Adaptive ViT encoder.",
        cluster_flag=True,
        cluster_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        cluster_x_axis_total_neurons=3,
        stack_num_layers=1,
    ),
}
_PRESET_DEFINITIONS[ExperimentPreset.LOW_RANK_EXPERT_WEIGHT] = _define_preset(
    description=(
        "Default config with adaptive low-rank dynamic weights inside expert "
        "feed-forward internals."
    ),
    weight_option_flag=True,
    weight_option=config.LowRankDynamicWeightConfig,
)


class ExperimentPresets(ImageClassifierPresetsBase):
    _supports_mixed_output_scorer_depth = True

    def __init__(self) -> None:
        super().__init__(
            _PRESET_DEFINITIONS,
            builder_type=VitExpertLinearAdaptiveConfigBuilder,
            default_preset=ExperimentPreset.BASELINE,
            runtime_factory=runtime_from_flat,
        )
        self.dataset_validator = self._validate_dataset

    def _validate_dataset(
        self, _preset: object, dataset: type, overrides: Mapping[str, object]
    ) -> None:
        self._mixed_source_names(dataset, overrides.get("mixed_image_sources"))

    def _dataset_config(self, dataset: type) -> dict[str, Any]:
        return {
            **super()._dataset_config(dataset),
            "image_patch_size": default_patch_size_for_dataset(dataset),
            "input_channels": dataset.num_channels,
            "image_height": dataset.default_height,
            "output_dim": dataset.num_classes,
        }

    def _build_for_dataset(
        self,
        dataset: type,
        values: dict[str, Any],
        build: Callable[..., ModelConfig],
        *,
        experiment_task: ExperimentTask | None = None,
    ) -> ModelConfig:
        task_values = {
            key: values.pop(key, getattr(config, key.upper()))
            for key in IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS
        }
        if experiment_task is not ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            return super()._build_for_dataset(
                dataset, values, build, experiment_task=experiment_task
            )

        if dataset is not MixedImagePretrainingExtended:
            raise ValueError(
                "The image objective task uses MixedImagePretrainingExtended."
            )
        source_names = self._mixed_source_names(
            dataset, values.pop("mixed_image_sources", None)
        )
        if tuple(
            dataset.sources
        ) != MIXED_IMAGE_CLASS_SOURCE_NAMES or source_names not in (
            None,
            MIXED_IMAGE_CLASS_SOURCE_NAMES,
        ):
            raise ValueError(
                "The image objective task requires the full seven-source bundle."
            )
        dataset_values = self._dataset_config(dataset)
        for key in ("input_dim", "image_height", "input_channels"):
            fixed_value = dataset_values[key]
            if values[key] != fixed_value:
                raise ValueError(f"{dataset.__name__} fixes {key}={fixed_value}.")
        for key in (
            "output_weight_mixture_num_experts",
            "output_weight_mixture_scorer_num_layers",
            *MIXED_IMAGE_HEAD_FIELDS,
        ):
            values.pop(key, None)
        reconstruction_settings = {
            key: values.pop(key, getattr(config, key.upper()))
            for key in RECONSTRUCTION_HEAD_FIELDS
        }
        mask_ratio = values.pop("mask_ratio", config.MASK_RATIO)
        mask_block_size = values.pop("mask_block_size", config.MASK_BLOCK_SIZE)
        values["output_dim"] = MIXED_IMAGE_CLASS_COUNT
        return ImageClassificationReconstructionModelConfig.for_objective(
            build(**values),
            mask_ratio=mask_ratio,
            mask_block_size=mask_block_size,
            reconstruction_settings=reconstruction_settings,
            **task_values,
        )


class Experiment(ExperimentBase):
    """Package-local Run Experiment Adapter."""

    def __init__(
        self,
        preset: ExperimentPreset | None = None,
        experiment_task=None,
        *,
        model_package,
        run_artifacts=None,
    ) -> None:
        super().__init__(
            preset=preset,
            experiment_task=experiment_task,
            model_package=model_package,
            run_artifacts=run_artifacts,
        )
