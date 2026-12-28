from dataclasses import dataclass
from typing import ClassVar

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class PredictiveCorrectionRecurrentConfig(RecurrentLayerConfig):
    _TRANSITION_CONFIG_FIELDS: ClassVar[tuple[str, ...]] = (
        "block_config",
        "upper_block_config",
    )

    upper_block_config: ConfigBase | None = optional_field(
        "Upper feedforward encoder. Omit to build an independent copy of the processor template."
    )
    lower_predictor_config: ConfigBase | None = optional_field(
        "Pointwise D-to-D predictor of the fixed evidence from the lower representation."
    )
    upper_predictor_config: ConfigBase | None = optional_field(
        "Pointwise D-to-D predictor of the lower representation from the upper one."
    )
    lower_feedforward_weight: float | None = optional_field(
        "Fraction of new lower activity from feedforward drive."
    )
    upper_feedforward_weight: float | None = optional_field(
        "Fraction of new upper activity from the corrected lower representation."
    )
    feedback_weight: float | None = optional_field(
        "Lower-level weight on the previous top-down prediction. The upper level has no feedback term."
    )
    lower_step_size: float | None = optional_field(
        "Nonnegative lower local MSE correction step."
    )
    upper_step_size: float | None = optional_field(
        "Nonnegative upper local MSE correction step."
    )
    max_level_elements: int | None = optional_field(
        "Maximum elements in one representation or a dense predictor weight matrix."
    )

    DEFAULTS = RecurrentDefaults(
        lower_feedforward_weight=0.33,
        upper_feedforward_weight=0.33,
        feedback_weight=0.33,
        lower_step_size=0.01,
        upper_step_size=0.01,
        max_level_elements=16_777_216,
    )

    def missing_transition_config_fields(self) -> tuple[str, ...]:
        return ("block_config",) if self.block_config is None else ()

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.predictive_correction.core import (
            PredictiveCorrectionRecurrent,
        )

        return PredictiveCorrectionRecurrent
