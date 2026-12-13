from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar, Protocol, runtime_checkable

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


@runtime_checkable
class _PatchStages(Protocol):
    def image_encoder_schedule(self) -> tuple[int, list[ConfigBase]]: ...


@dataclass
class MaskedImageModelConfig(ModelConfig):
    """Image geometry and native encoder stages for masked pixel reconstruction."""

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
        for field in (
            "reconstruction_head_bank_size",
            "reconstruction_head_matrix_scorer_depth",
            "reconstruction_head_bias_generator_depth",
        ):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{field} must be a positive integer when set.")

    @property
    def reconstruction_enabled(self) -> bool:
        return True

    @property
    def image_patch(self) -> PatchConfig | None:
        return self.__image_patch(self.experiment_config)

    @staticmethod
    def __image_patch(stages: ConfigBase | None) -> PatchConfig | None:
        patch = getattr(stages, "patch_config", None)
        if patch is None and not isinstance(stages, _PatchStages):
            return None
        if not isinstance(patch, PatchConfig):
            raise TypeError("Image reconstruction requires an image patch embedding.")
        return patch

    def validate_patch_reconstruction(self, *, output_dim: int | None) -> None:
        """Check the resolved encoder and grid before allocating either model."""
        patch = self.image_patch
        if patch is None:
            return
        geometry = patch.geometry()
        geometry.validate_coverage(self.image_height, self.image_width)
        if patch.num_input_channels != self.image_channels:
            raise ValueError(
                "Masked-image patch geometry must match the dataset channels."
            )
        if output_dim != self.image_channels * geometry.patch_size**2:
            raise ValueError("The decoder output width must match one image patch.")
        if self.sequence_length != geometry.sequence_length(
            self.image_height, self.image_width
        ):
            raise ValueError(
                "Encoder sequence length must match the image patch grid and prefix tokens."
            )
        stages = self.experiment_config
        if not isinstance(stages, _PatchStages):
            raise TypeError(
                "Patch reconstruction requires a native image encoder schedule."
            )
        growth, _ = stages.image_encoder_schedule()
        if growth:
            raise ValueError(
                "Image reconstruction requires one encoded token per original patch. "
                f"Disable sequence expansion (configured growth {growth})."
            )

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
        if (
            isinstance(mask_ratio, bool)
            or not isinstance(mask_ratio, (int, float))
            or not 0 < mask_ratio < 1
        ):
            raise ValueError("mask_ratio must be strictly between zero and one.")
        if type(mask_block_size) is not int or mask_block_size < 1:
            raise ValueError("mask_block_size must be a positive integer.")
        channels, height, width = (
            dataset.num_channels,
            dataset.default_height,
            dataset.default_width,
        )
        if mask_block_size >= max(height, width):
            raise ValueError(
                "mask_block_size must leave at least two spatial blocks per image."
            )
        stages = backbone.experiment_config
        if stages is None:
            raise ValueError("Masked-image pretraining requires native encoder stages.")
        patch = cls.__image_patch(stages)
        if patch is not None:
            if patch.num_input_channels != channels:
                raise ValueError(
                    "Masked-image patch geometry must match the dataset channels."
                )
            reconstruction_width = channels * patch.geometry().patch_size ** 2
            stages = replace(stages, output_config=None)
        else:
            reconstruction_width = channels * height * width
            if backbone.input_dim != reconstruction_width:
                raise ValueError(
                    "Flattened input_dim must match the dataset image dimensions."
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
