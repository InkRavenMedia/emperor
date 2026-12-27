import math
from typing import TYPE_CHECKING

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._masks.config import (
    AxisMaskConfig,
    BroadcastSumMaskConfig,
    DiagonalAxisMaskConfig,
    OuterProductMaskConfig,
    TopSliceAxisMaskConfig,
)
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveGeneratorValidatorBase,
)

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._masks.base import AxisMaskAbstract


class AxisMaskValidator(AdaptiveGeneratorValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS = {"mask_transition_width", "share_generator_flag"}

    @classmethod
    def validate(cls, model: "AxisMaskAbstract") -> None:
        cls.validate_generator_config_fields(model.cfg)
        cls.validate_model_config(model.cfg)

    @classmethod
    def validate_generator_config_fields(cls, cfg: AxisMaskConfig) -> None:
        super().validate_generator_config_fields(cfg)
        assert cfg.mask_threshold is not None
        assert cfg.mask_surrogate_scale is not None
        assert cfg.mask_floor is not None
        cls._validate_mask_threshold(cfg.mask_threshold)
        cls._validate_mask_surrogate_scale(cfg.mask_surrogate_scale)
        cls._validate_mask_floor(cfg.mask_floor)
        if isinstance(cfg, (OuterProductMaskConfig, BroadcastSumMaskConfig)):
            cls._validate_generator_sharing(cfg)
        if not isinstance(cfg, (TopSliceAxisMaskConfig, DiagonalAxisMaskConfig)):
            return
        mask_transition_width = cfg.mask_transition_width
        if mask_transition_width is None:
            return
        if not isinstance(mask_transition_width, float):
            raise TypeError(
                f"mask_transition_width must be float for {type(cfg).__name__}, got "
                f"{type(mask_transition_width).__name__}"
            )
        cls._validate_mask_transition_width(mask_transition_width)

    @staticmethod
    def _validate_generator_sharing(
        cfg: OuterProductMaskConfig | BroadcastSumMaskConfig,
    ) -> None:
        flag = cfg.share_generator_flag
        if flag is not None and not isinstance(flag, bool):
            raise TypeError(
                f"share_generator_flag must be bool for {type(cfg).__name__}, "
                f"got {type(flag).__name__}."
            )
        if flag and cfg.input_dim != cfg.output_dim:
            raise ValueError(
                f"{type(cfg).__name__} with share_generator_flag=True requires "
                f"matching input and output dimensions, received "
                f"input_dim={cfg.input_dim} and output_dim={cfg.output_dim}."
            )

    @staticmethod
    def _validate_mask_threshold(mask_threshold: float) -> None:
        if not 0.0 <= mask_threshold <= 1.0:
            raise ValueError(
                "mask_threshold must be between 0.0 and 1.0 inclusive, "
                f"received {mask_threshold!r}."
            )

    @staticmethod
    def _validate_mask_surrogate_scale(mask_surrogate_scale: float) -> None:
        if not math.isfinite(mask_surrogate_scale):
            raise ValueError(
                "mask_surrogate_scale must be finite, "
                f"received {mask_surrogate_scale!r}."
            )
        if mask_surrogate_scale < 0.0:
            raise ValueError(
                "mask_surrogate_scale must be greater than or equal to 0.0, "
                f"received {mask_surrogate_scale!r}."
            )

    @staticmethod
    def _validate_mask_floor(mask_floor: float) -> None:
        if not 0.0 <= mask_floor < 1.0:
            raise ValueError(
                "mask_floor must be between 0.0 inclusive and 1.0 exclusive, "
                f"received {mask_floor!r}."
            )

    @staticmethod
    def _validate_mask_transition_width(mask_transition_width: float) -> None:
        if not math.isfinite(mask_transition_width):
            raise ValueError(
                "mask_transition_width must be finite, "
                f"received {mask_transition_width!r}."
            )
        if mask_transition_width <= 0.0:
            raise ValueError(
                "mask_transition_width must be greater than 0.0, "
                f"received {mask_transition_width!r}."
            )
