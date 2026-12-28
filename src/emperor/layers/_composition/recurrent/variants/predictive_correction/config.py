from dataclasses import dataclass, field
from typing import ClassVar

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class PredictiveCorrectionRecurrentConfig(RecurrentLayerConfig):
    """Two bottom-up encoders with local prediction-error corrections."""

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
    lower_feedforward_weight: float = field(
        default=0.33,
        metadata={"help": "Fraction of new lower activity from feedforward drive."},
    )
    upper_feedforward_weight: float = field(
        default=0.33,
        metadata={
            "help": "Fraction of new upper activity from the corrected lower representation."
        },
    )
    feedback_weight: float = field(
        default=0.33,
        metadata={
            "help": "Lower-level weight on the previous top-down prediction. The upper level has no feedback term."
        },
    )
    lower_step_size: float = field(
        default=0.01, metadata={"help": "Nonnegative lower local MSE correction step."}
    )
    upper_step_size: float = field(
        default=0.01, metadata={"help": "Nonnegative upper local MSE correction step."}
    )
    max_level_elements: int = field(
        default=16_777_216,
        metadata={
            "help": "Maximum elements in one representation or a dense predictor weight matrix."
        },
    )

    def missing_transition_config_fields(self) -> tuple[str, ...]:
        # An absent upper template inherits the lower template at construction.
        return ("block_config",) if self.block_config is None else ()

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.predictive_correction.core import (
            PredictiveCorrectionRecurrent,
        )

        return PredictiveCorrectionRecurrent
