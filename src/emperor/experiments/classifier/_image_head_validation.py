from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from emperor.config import BaseOptions, ConfigBase
from emperor.patch import PatchConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        AdaptiveParameterInputOrderOptions,
        GroupingConfig,
    )
    from emperor.config import ModelConfig
    from emperor.experiments.classifier._image_head import ImageHeadBiasOptions
    from emperor.experiments.classifier._masked_image_config import (
        MaskedImageModelConfig,
    )


class ImageHeadValidator(BaseOptions.VALIDATOR):
    @staticmethod
    def validate_adaptive_config(
        adaptive: AdaptiveParameterAugmentationConfig | None,
    ) -> None:
        if adaptive is None:
            raise ValueError(
                "An adaptive image head requires an adaptive configuration."
            )

    @staticmethod
    def validate_bias_option(
        bias_option: ImageHeadBiasOptions | None, has_adaptive_bias: bool
    ) -> None:
        from emperor.experiments.classifier._image_head import ImageHeadBiasOptions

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

    @staticmethod
    def validate_row_grouping(reconstruction_rows_per_image: int | None) -> None:
        if reconstruction_rows_per_image is not None:
            raise ValueError(
                "Reconstruction head grouping requires SEQUENCE scope per image."
            )

    @staticmethod
    def validate_sequence_grouping(
        grouping: GroupingConfig,
        sequence_length: int,
        input_order: AdaptiveParameterInputOrderOptions,
    ) -> None:
        if grouping.sequence_length not in (None, sequence_length):
            raise ValueError(f"Head grouping uses {sequence_length} rows per image.")
        if grouping.input_order not in (None, input_order):
            raise ValueError(
                "Image head SEQUENCE grouping requires BATCH_FIRST input order."
            )


class ImageHeadConfigValidator:
    @staticmethod
    def validate_optional_head_sizes(
        config: ModelConfig, fields: tuple[str, ...]
    ) -> None:
        for field in fields:
            value = getattr(config, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{field} must be a positive integer when set.")


class MixedImageClassifierConfigValidator(ImageHeadConfigValidator):
    @staticmethod
    def validate_bank_size(num_experts: int) -> None:
        if type(num_experts) is not int or num_experts < 1:
            raise ValueError(
                "output_weight_mixture_num_experts must be a positive integer."
            )

    @staticmethod
    def validate_scorer_depth(num_layers: int) -> None:
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError(
                "output_weight_mixture_scorer_num_layers must be a positive integer."
            )

    @staticmethod
    def validate_classifier_stages(
        stages: ConfigBase | None, config: ModelConfig
    ) -> None:
        if stages is None or config.hidden_dim is None:
            raise ValueError(
                "Mixed image classification requires classifier stages and a hidden dimension."
            )

    @staticmethod
    def validate_output_projection(head: object) -> None:
        if not isinstance(head, ConfigBase):
            raise ValueError(
                "Mixed image classification requires an output projection."
            )


@runtime_checkable
class PatchStages(Protocol):
    def image_encoder_schedule(self) -> tuple[int, list[ConfigBase]]: ...


class MaskedImageModelConfigValidator(ImageHeadConfigValidator):
    @staticmethod
    def validate_image_patch(patch: object) -> None:
        if not isinstance(patch, PatchConfig):
            raise TypeError("Image reconstruction requires an image patch embedding.")

    @classmethod
    def validate_patch_reconstruction(
        cls, config: MaskedImageModelConfig, output_dim: int | None
    ) -> None:
        patch = config.image_patch
        if patch is None:
            return
        geometry = patch.geometry()
        geometry.validate_coverage(config.image_height, config.image_width)
        cls.validate_patch_channels(patch, config.image_channels)
        if output_dim != config.image_channels * geometry.patch_size**2:
            raise ValueError("The decoder output width must match one image patch.")
        if config.sequence_length != geometry.sequence_length(
            config.image_height, config.image_width
        ):
            raise ValueError(
                "Encoder sequence length must match the image patch grid and prefix tokens."
            )
        cls.validate_encoder_schedule(config.experiment_config)

    @staticmethod
    def validate_encoder_schedule(stages: ConfigBase | None) -> None:
        if not isinstance(stages, PatchStages):
            raise TypeError(
                "Patch reconstruction requires a native image encoder schedule."
            )
        growth, _ = stages.image_encoder_schedule()
        if growth:
            raise ValueError(
                "Image reconstruction requires one encoded token per original patch. "
                f"Disable sequence expansion (configured growth {growth})."
            )

    @staticmethod
    def validate_mask_settings(mask_ratio: object, mask_block_size: object) -> None:
        if (
            isinstance(mask_ratio, bool)
            or not isinstance(mask_ratio, (int, float))
            or not 0 < mask_ratio < 1
        ):
            raise ValueError("mask_ratio must be strictly between zero and one.")
        if type(mask_block_size) is not int or mask_block_size < 1:
            raise ValueError("mask_block_size must be a positive integer.")

    @staticmethod
    def validate_mask_block_coverage(
        mask_block_size: int, height: int, width: int
    ) -> None:
        if mask_block_size >= max(height, width):
            raise ValueError(
                "mask_block_size must leave at least two spatial blocks per image."
            )

    @staticmethod
    def validate_encoder_stages(stages: ConfigBase | None) -> None:
        if stages is None:
            raise ValueError("Masked-image pretraining requires native encoder stages.")

    @staticmethod
    def validate_patch_channels(patch: PatchConfig, channels: int) -> None:
        if patch.num_input_channels != channels:
            raise ValueError(
                "Masked-image patch geometry must match the dataset channels."
            )

    @staticmethod
    def validate_flattened_input_dim(
        input_dim: int | None, reconstruction_width: int
    ) -> None:
        if input_dim != reconstruction_width:
            raise ValueError(
                "Flattened input_dim must match the dataset image dimensions."
            )
