from typing import TYPE_CHECKING

from torch.types import Tensor

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._validation import (
    _validate_generator_depth,
)

from .config import WeightNormalizationConfig
from .options import WeightNormalizationOptions, WeightNormalizationPositionOptions

if TYPE_CHECKING:
    from .base import WeightNormalizationPolicy


class WeightNormalizationValidator(ValidatorBase):
    @classmethod
    def validate(cls, model: "WeightNormalizationPolicy") -> None:
        cls.validate_config(model.cfg)

    @classmethod
    def validate_config(cls, cfg) -> None:
        if not isinstance(cfg, WeightNormalizationConfig):
            raise TypeError(
                "WeightNormalizationPolicy requires a WeightNormalizationConfig."
            )
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        _validate_generator_depth(cfg.generator_depth)
        cls.validate_normalization_option(cfg.normalization_option)
        cls.validate_normalization_position_option(cfg.normalization_position_option)
        cls.validate_normalization_learnable_scale_flag(
            cfg.normalization_learnable_scale_flag
        )
        cls.validate_learnable_scale_position(cfg)
        if cfg.normalization_option is WeightNormalizationOptions.DISABLED:
            raise ValueError(
                "Use normalization_config=None to disable normalization; "
                "a supplied config requires an enabled normalization_option."
            )

    @staticmethod
    def validate_learnable_scale_position(cfg) -> None:
        if (
            cfg.normalization_position_option
            is WeightNormalizationPositionOptions.AFTER_DEPTH_SUM
            and cfg.normalization_learnable_scale_flag
        ):
            raise ValueError(
                "normalization_learnable_scale_flag must be False for AFTER_DEPTH_SUM; "
                "learnable normalization scales apply only before the depth sum."
            )

    @staticmethod
    def validate_normalization_learnable_scale_flag(flag) -> None:
        if type(flag) is not bool:
            raise ValueError(
                f"Unsupported normalization_learnable_scale_flag value: {flag!r}."
            )

    @staticmethod
    def validate_normalization_option(normalization_option) -> None:
        if not isinstance(normalization_option, WeightNormalizationOptions):
            raise ValueError(
                f"Unsupported normalization_option value: {normalization_option!r}."
            )

    @staticmethod
    def validate_normalization_position_option(normalization_position_option) -> None:
        if not isinstance(
            normalization_position_option, WeightNormalizationPositionOptions
        ):
            raise ValueError(
                "Unsupported normalization_position_option value: "
                f"{normalization_position_option!r}."
            )

    @classmethod
    def validate_forward_options(cls, model: "WeightNormalizationPolicy") -> None:
        cls.validate_normalization_option(model.normalization_option)
        cls.validate_normalization_position_option(model.normalization_position_option)

    @staticmethod
    def validate_depth_axis(
        vectors: Tensor, generator_depth: int, depth_axis: int
    ) -> None:
        if vectors.ndim < 2 or vectors.shape[depth_axis] != generator_depth:
            raise ValueError(
                f"Normalization expects {generator_depth} depths on axis {depth_axis}, "
                f"received shape {tuple(vectors.shape)}."
            )
