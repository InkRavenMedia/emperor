from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar, cast

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
)
from emperor.config import ConfigBase, ModelConfig
from emperor.datasets.image.classification import MixedImageClassification
from emperor.experiments.classifier._image_head import (
    ImageHeadBiasOptions as ReconstructionHeadBiasOptions,
)
from emperor.experiments.classifier._image_head import (
    ImageHeadOptions as ReconstructionHeadOptions,
)
from emperor.experiments.classifier._image_head import (
    ImageHeadResidualOptions as ReconstructionHeadResidualOptions,
)
from emperor.experiments.classifier._image_head_validation import (
    MaskedImageModelConfigValidator,
    PatchStages,
)
from emperor.patch import PatchConfig

RECONSTRUCTION_HEAD_FIELDS = (
    "reconstruction_head_option",
    "reconstruction_head_bank_size",
    "reconstruction_head_matrix_scorer_depth",
    "reconstruction_head_bias_generator_depth",
    "reconstruction_head_residual_option",
    "reconstruction_head_bias_option",
    "reconstruction_head_adaptive_config",
)
MASKED_IMAGE_TASK_FIELDS = (
    "mask_ratio",
    "mask_block_size",
    *RECONSTRUCTION_HEAD_FIELDS,
)


@dataclass
class MaskedImageModelConfig(ModelConfig):
    VALIDATOR = MaskedImageModelConfigValidator

    DEFAULT_RECONSTRUCTION_HEAD_BANK_SIZE: ClassVar[int] = 4

    mask_ratio: float = 0.5
    mask_block_size: int = 4
    image_channels: int = 3
    image_height: int = 32
    image_width: int = 32
    source_names: tuple[str, ...] | None = None
    reconstruction_head_option: ReconstructionHeadOptions = (
        ReconstructionHeadOptions.LINEAR
    )
    reconstruction_head_bank_size: int | None = None
    reconstruction_head_matrix_scorer_depth: int | None = None
    reconstruction_head_bias_generator_depth: int | None = None
    reconstruction_head_residual_option: ReconstructionHeadResidualOptions | None = None
    reconstruction_head_bias_option: ReconstructionHeadBiasOptions | None = None
    reconstruction_head_adaptive_config: AdaptiveParameterAugmentationConfig | None = (
        None
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_optional_head_sizes(
            self,
            (
                "reconstruction_head_bank_size",
                "reconstruction_head_matrix_scorer_depth",
                "reconstruction_head_bias_generator_depth",
            ),
        )

    @property
    def reconstruction_enabled(self) -> bool:
        return True

    @property
    def image_patch(self) -> PatchConfig | None:
        return self.__image_patch(self.experiment_config)

    @classmethod
    def __image_patch(cls, stages: ConfigBase | None) -> PatchConfig | None:
        patch = getattr(stages, "patch_config", None)
        if patch is None and not isinstance(stages, PatchStages):
            return None
        cls.VALIDATOR.validate_image_patch(patch)
        return cast(PatchConfig, patch)

    def validate_patch_reconstruction(self, *, output_dim: int | None) -> None:
        self.VALIDATOR.validate_patch_reconstruction(self, output_dim)

    def reconstruction_rows_per_image(self) -> int:
        patch = self.image_patch
        if patch is None:
            return 1
        return patch.geometry().patch_count(self.image_height, self.image_width)

    @classmethod
    def from_backbone(
        cls,
        backbone: ModelConfig,
        mask_ratio: object,
        mask_block_size: object,
        *,
        dataset: type[Any] = MixedImageClassification,
        source_names: tuple[str, ...] | None = None,
        **reconstruction_head_settings: Any,
    ) -> MaskedImageModelConfig:
        cls.VALIDATOR.validate_mask_settings(mask_ratio, mask_block_size)
        mask_ratio = cast(float, mask_ratio)
        mask_block_size = cast(int, mask_block_size)
        channels, height, width = (
            dataset.num_channels,
            dataset.default_height,
            dataset.default_width,
        )
        cls.VALIDATOR.validate_mask_block_coverage(mask_block_size, height, width)
        stages = backbone.experiment_config
        cls.VALIDATOR.validate_encoder_stages(stages)
        stages = cast(ConfigBase, stages)
        patch = cls.__image_patch(stages)
        if patch is not None:
            cls.VALIDATOR.validate_patch_channels(patch, channels)
            reconstruction_width = channels * patch.geometry().patch_size ** 2
            stages = replace(stages, output_config=None)
        else:
            reconstruction_width = channels * height * width
            cls.VALIDATOR.validate_flattened_input_dim(
                backbone.input_dim, reconstruction_width
            )
            stages = replace(stages, output_model_config=None)
        values = {
            item.name: getattr(backbone, item.name) for item in fields(ModelConfig)
        }
        values.update(experiment_config=stages, output_dim=reconstruction_width)
        config = cls(
            **values,
            mask_ratio=mask_ratio,
            mask_block_size=mask_block_size,
            image_channels=channels,
            image_height=height,
            image_width=width,
            source_names=source_names,
            **reconstruction_head_settings,
        )
        if config.reconstruction_enabled:
            config.validate_patch_reconstruction(output_dim=reconstruction_width)
        return config
