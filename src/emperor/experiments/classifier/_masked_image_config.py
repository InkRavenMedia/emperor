from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from emperor.config import ModelConfig
from emperor.datasets.image.classification import MixedImageClassification
from emperor.patch import PatchConfig


@dataclass
class MaskedImageModelConfig(ModelConfig):
    """Image geometry and native encoder stages for masked pixel reconstruction."""

    mask_ratio: float = 0.5
    mask_block_size: int = 4
    image_channels: int = 3
    image_height: int = 32
    image_width: int = 32
    source_names: tuple[str, ...] | None = None

    @classmethod
    def from_backbone(
        cls,
        backbone: ModelConfig,
        mask_ratio: object,
        mask_block_size: object,
        *,
        dataset: type[Any] = MixedImageClassification,
        source_names: tuple[str, ...] | None = None,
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
        patch = getattr(stages, "patch_config", None)
        if isinstance(patch, PatchConfig):
            if patch.patch_size is None or patch.num_input_channels != channels:
                raise ValueError(
                    "Masked-image patch geometry must match the dataset channels."
                )
            reconstruction_width = channels * patch.patch_size**2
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
        return cls(
            **values,
            mask_ratio=mask_ratio,
            mask_block_size=mask_block_size,
            image_channels=channels,
            image_height=height,
            image_width=width,
            source_names=source_names,
        )
