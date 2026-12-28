import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import Any, cast

import torch
from torch import Tensor, nn

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.config import ModelConfig
from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
    MixedImagePretrainingExtended,
)
from emperor.experiments import (
    IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS,
    ExperimentTask,
    ImageClassificationReconstructionObjective,
)
from emperor.experiments.classifier import (
    MIXED_IMAGE_HEAD_FIELDS,
    RECONSTRUCTION_HEAD_FIELDS,
    ImageHeadOptions,
    MaskedImageModelConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from emperor.neuron import LocalLearningBatch
from emperor.supervision import SupervisionConfig, SupervisionPlan, SupervisionTask
from model_runtime.packages import ImageClassifierPresetsBase
from models._masked_image import MaskedImageReadout
from models._masked_image_decoder import resolve_reconstruction_head
from models._projection_model import projection_stack_config
from models._supervision import (
    EncoderSupervisionConfig,
    supervision_requested,
    supervision_settings,
)
from models.vit._classifier import ImageTokenBackbone
from models.vit._supervision import PatchTargets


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
    supervision_configs: tuple[SupervisionConfig, ...] | None = field(
        default=None,
        kw_only=True,
        repr=False,
        metadata={
            "help": "Training-only supervision on the completed image encoder output."
        },
    )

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
        supervision = supervision_settings(backbone)
        if supervision and not reconstruct:
            raise ValueError("ViT supervision requires masked reconstruction.")
        if supervision and not classify:
            from emperor.supervision import SupervisionOptions

            for site, terms in supervision.items():
                for term in terms:
                    if term.option in (
                        SupervisionOptions.CLASSIFICATION_CONSISTENCY,
                        SupervisionOptions.IMPROVEMENT_PREDICTION,
                        SupervisionOptions.AUXILIARY_TASK_DISCOVERY,
                    ):
                        raise ValueError(
                            f"{site.name} {term.option} requires a classifier. Set OBJECTIVE=BOTH."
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


class ImageClassificationReconstruction(MaskedImageReadout, nn.Module):
    def __init__(self, config: ImageClassificationReconstructionModelConfig) -> None:
        super().__init__()
        self.cfg = config
        settings = EncoderSupervisionConfig.for_encoder(config)
        self._local_learning = LocalLearningBatch.cluster_for(config) is not None
        if settings is not None and (
            self._local_learning or config.reconstruction_head_config is None
        ):
            raise ValueError(
                "ViT supervision requires masked reconstruction with ordinary backpropagation."
            )
        if config.reconstruction_head_config is not None:
            config.validate_patch_reconstruction(
                output_dim=config.reconstruction_head_config.output_dim
            )
        self.encoder = ImageTokenBackbone()
        self.encoder.build_backbone(config)
        class_head = config.classifier_head_config
        self.classifier = class_head.build() if class_head is not None else None
        self.decoder = None
        if config.reconstruction_head_config is not None:
            self._build_image_decoder(config, config.reconstruction_head_config)
        assert config.hidden_dim is not None
        self.supervision = (
            None
            if settings is None
            else SupervisionPlan.for_model(
                self.encoder,
                hidden_dim=config.hidden_dim,
                classifier=self.classifier,
                num_classes=config.output_dim if self.classifier is not None else None,
                settings=settings,
            )
        )

    def forward(
        self,
        images: Tensor,
        *,
        mask: Tensor | None = None,
        classify: bool = True,
        reconstruct: bool = True,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        classifier = self.classifier if classify else None
        decoder = self.decoder if reconstruct else None
        if mask is not None and self.decoder is None:
            raise ValueError(
                "An image mask requires a reconstruction-enabled objective."
            )
        if decoder is not None and mask is None:
            mask = self.spatial_mask(images, deterministic=not self.training)
        student = images if mask is None else self._mask_image(images, mask)
        guidance = targets = None
        if (
            self.supervision is not None
            and self.training
            and torch.is_grad_enabled()
            and mask is not None
            and (task := SupervisionTask.current(self, images)).enabled
        ):
            if self.supervision.needs_errors and decoder is None:
                raise ValueError(
                    "Difficulty supervision requires reconstruction during a masked training call."
                )
            assert self.patch_geometry is not None
            targets = PatchTargets(self.patch_geometry, mask)
            guidance = self.supervision(
                self.encoder,
                student,
                images,
                batch=targets.batch(self.mask_ratio, task.labels),
                classifier=self.classifier,
            )
            encoded = guidance.output
        else:
            encoded = self.encoder(student)
        logits = reconstruction = None
        class_auxiliary = reconstruction_auxiliary = None
        if classifier is not None:
            logits = (
                guidance.classify(classifier)
                if guidance is not None
                else classifier(encoded.hidden[:, 0, :])
            )
            class_auxiliary = LayerState.module_loss(classifier)
        if decoder is not None:
            features = (
                encoded.hidden.detach() if self._local_learning else encoded.hidden
            )
            reconstruction = self._decode_image(features, images)
            reconstruction_auxiliary = LayerState.module_loss(decoder)
        if guidance is not None:
            assert self.supervision is not None and targets is not None
            errors = (
                targets.errors(reconstruction, images)
                if self.supervision.needs_errors and reconstruction is not None
                else None
            )
            encoded.loss = LayerState.sum_losses(
                encoded.loss, guidance.loss(logits=logits, errors=errors)
            )
        auxiliary = LayerState.sum_losses(
            encoded.loss, class_auxiliary, reconstruction_auxiliary
        )
        return logits, reconstruction, auxiliary


class VitImageObjectivePresetsBase(ImageClassifierPresetsBase):
    _image_objective_defaults: ModuleType

    def _validate_dataset(
        self, _preset: object, dataset: type, overrides: Mapping[str, object]
    ) -> None:
        self._mixed_source_names(dataset, overrides.get("mixed_image_sources"))

    def _build_for_dataset(
        self,
        dataset: type,
        values: dict[str, Any],
        build: Callable[..., ModelConfig],
        *,
        experiment_task: ExperimentTask | None = None,
    ) -> ModelConfig:
        config = self._image_objective_defaults
        task_values = {
            key: values.pop(key, getattr(config, key.upper()))
            for key in IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS
        }
        if experiment_task is not ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            if supervision_requested(values, config):
                raise ValueError(
                    "ViT supervision requires the image classification and reconstruction task."
                )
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
        if tuple(dataset.sources) != MIXED_IMAGE_CLASS_SOURCE_NAMES:
            raise ValueError(
                "The image objective task requires the canonical source order."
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
            requested_source_names=source_names,
            **task_values,
        )
