from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field

from .options import WeightNormalizationOptions, WeightNormalizationPositionOptions


@dataclass
class WeightNormalizationConfig(ConfigBase):
    generator_depth: int | None = optional_field(
        "Required positive generator depth; scales are per depth before the depth sum."
    )
    normalization_option: WeightNormalizationOptions | None = optional_field(
        "Required weight normalization method. Omit the policy config for no normalization."
    )
    normalization_position_option: WeightNormalizationPositionOptions | None = (
        optional_field("Required normalization position, including explicit DISABLED.")
    )
    normalization_learnable_scale_flag: bool | None = optional_field(
        "Required boolean controlling normalization scales and clamp limits; "
        "must be False for AFTER_DEPTH_SUM."
    )

    def _registry_owner(self) -> type:
        from .base import WeightNormalizationPolicy

        return WeightNormalizationPolicy
