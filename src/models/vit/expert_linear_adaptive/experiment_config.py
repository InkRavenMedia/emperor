import math
from dataclasses import dataclass, field, replace
from typing import Any, cast

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.config import ModelConfig, optional_field
from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
    MixedImagePretrainingExtended,
)
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.experiments import ImageClassificationReconstructionObjective
from emperor.experiments.classifier import (
    ImageHeadOptions,
    MaskedImageModelConfig,
)
from emperor.layers import (
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import LocalLearningBatch, NeuronClusterConfig
from emperor.patch import PatchConfig
from models._image_patches import ImagePatchStages
from models._masked_image_decoder import resolve_reconstruction_head
from models._projection_model import projection_stack_config


@dataclass
class ExperimentConfig(ImagePatchStages):
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    patch_config: PatchConfig | None = optional_field(
        "Config for image patch extraction and projection."
    )
    positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field("Config for image positional embeddings added to patches.")
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the transformer encoder or a cluster of transformer encoders."
    )
    output_config: LinearLayerConfig | None = optional_field(
        "Config for the [CLS] classification head."
    )


@dataclass
class ImageClassificationReconstructionModelConfig(MaskedImageModelConfig):
    objective: ImageClassificationReconstructionObjective = (
        ImageClassificationReconstructionObjective.BOTH
    )
    class_vocabulary: str = MIXED_IMAGE_CLASS_VOCABULARY
    classifier_head_option: ImageHeadOptions | None = None
    classifier_head_bank_size: int | None = None
    classifier_head_config: LinearLayerConfig | None = None
    reconstruction_head_config: LinearLayerConfig | None = None
    reconstruction_loss_weight: float = 1.0

    @property
    def reconstruction_enabled(self) -> bool:
        return (
            self.objective
            is not ImageClassificationReconstructionObjective.CLASSIFICATION
        )

    @classmethod
    def for_objective(
        cls,
        backbone: ModelConfig,
        *,
        objective: object,
        classifier_head_option: object,
        classifier_head_bank_size: int,
        reconstruction_loss_weight: object,
        mask_ratio: float,
        mask_block_size: int,
        reconstruction_settings: dict[str, Any],
        requested_source_names: tuple[str, ...] | None = None,
    ) -> "ImageClassificationReconstructionModelConfig":
        if not isinstance(objective, ImageClassificationReconstructionObjective):
            raise ValueError("Select a classification/reconstruction objective.")
        if (
            LocalLearningBatch.cluster_for(backbone) is not None
            and objective is not ImageClassificationReconstructionObjective.BOTH
        ):
            raise ValueError(
                "Local learning requires joint classification and reconstruction for this task."
            )
        if not isinstance(classifier_head_option, ImageHeadOptions):
            raise ValueError("Select a linear or adaptive-linear classifier head.")
        if type(classifier_head_bank_size) is not int or classifier_head_bank_size < 1:
            raise ValueError("classifier_head_bank_size must be a positive integer.")
        if (
            isinstance(reconstruction_loss_weight, bool)
            or not isinstance(reconstruction_loss_weight, (int, float))
            or not math.isfinite(reconstruction_loss_weight)
            or reconstruction_loss_weight <= 0
        ):
            raise ValueError("reconstruction_loss_weight must be finite and positive.")

        source_names = (
            MIXED_IMAGE_LABELED_SOURCE_NAMES
            if objective is ImageClassificationReconstructionObjective.BOTH
            else MIXED_IMAGE_CLASS_SOURCE_NAMES
        )
        if (
            requested_source_names is not None
            and requested_source_names != source_names
        ):
            raise ValueError(
                f"The {objective.value} objective uses only these sources in order. "
                f"{', '.join(source_names)}."
            )

        classify = (
            objective is not ImageClassificationReconstructionObjective.RECONSTRUCTION
        )
        reconstruct = (
            objective is not ImageClassificationReconstructionObjective.CLASSIFICATION
        )
        settings = (
            _reconstruction_settings(reconstruction_settings) if reconstruct else {}
        )
        config = cast(
            ImageClassificationReconstructionModelConfig,
            cls.from_backbone(
                backbone,
                mask_ratio if reconstruct else cls.mask_ratio,
                mask_block_size if reconstruct else cls.mask_block_size,
                dataset=MixedImagePretrainingExtended,
                source_names=source_names,
                objective=objective,
                reconstruction_loss_weight=float(reconstruction_loss_weight),
                **settings,
            ),
        )
        reconstruction = None
        if reconstruct:
            reconstruction = resolve_reconstruction_head(
                config, rows_per_image=config.reconstruction_rows_per_image()
            )
        classifier = None
        adaptive = (
            classify and classifier_head_option is ImageHeadOptions.ADAPTIVE_LINEAR
        )
        if classify:
            assert config.hidden_dim is not None
            classifier = _classifier_projection(
                config.hidden_dim, classifier_head_option, classifier_head_bank_size
            )
        return replace(
            config,
            output_dim=MIXED_IMAGE_CLASS_COUNT if classify else config.output_dim,
            classifier_head_option=classifier_head_option if classify else None,
            classifier_head_bank_size=classifier_head_bank_size if adaptive else None,
            classifier_head_config=classifier,
            reconstruction_head_config=reconstruction,
        )


def _classifier_projection(
    hidden_dim: int, option: ImageHeadOptions, bank_size: int
) -> LinearLayerConfig:
    linear = LinearLayerConfig(
        input_dim=hidden_dim, output_dim=MIXED_IMAGE_CLASS_COUNT, bias_flag=True
    )
    augmentation = None
    if option is ImageHeadOptions.ADAPTIVE_LINEAR:
        augmentation = AdaptiveParameterAugmentationConfig(
            weight_config=MatrixWeightsMixtureConfig(
                num_experts=bank_size,
                model_config=projection_stack_config(
                    LinearLayerConfig(bias_flag=True),
                    num_layers=1,
                    hidden_dim=hidden_dim,
                ),
            )
        )
    return option.build_projection(linear, augmentation)


def _reconstruction_settings(settings: dict[str, Any]) -> dict[str, Any]:
    values = dict(settings)
    option = values.get("reconstruction_head_option", ImageHeadOptions.LINEAR)
    if not isinstance(option, ImageHeadOptions):
        raise ValueError("Select a linear or adaptive-linear reconstruction head.")
    if option is ImageHeadOptions.LINEAR:
        values["reconstruction_head_bank_size"] = None
        return values

    augmentation = values.get("reconstruction_head_adaptive_config")
    bank_size = values.get("reconstruction_head_bank_size")
    weight = None
    if augmentation is not None:
        weight = augmentation.weight_config
        if not isinstance(weight, MatrixWeightsMixtureConfig):
            raise ValueError(
                "The adaptive reconstruction head requires a matrix weight bank."
            )
        if bank_size is None:
            bank_size = weight.num_experts
    if bank_size is None:
        bank_size = 48
    if weight is not None and augmentation is not None:
        values["reconstruction_head_adaptive_config"] = replace(
            augmentation, weight_config=replace(weight, num_experts=bank_size)
        )
    values["reconstruction_head_bank_size"] = bank_size
    return values
