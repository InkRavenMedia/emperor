from dataclasses import dataclass

from emperor.config import optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class MultiRateRecurrentConfig(RecurrentLayerConfig):
    minimum_rate: float | None = optional_field(
        "Smallest nominal feature update rate in (0, 1]."
    )
    slow_readout_threshold: float | None = optional_field(
        "Read nominal rates up to this cutoff. Defaults to sqrt(minimum_rate)."
    )
    jitter_factor: float | None = optional_field(
        "Training exponent bound J >= 1. Set 1 for fixed rates."
    )
    rms_epsilon: float | None = optional_field(
        "Positive variance offset in both gain-free RMS normalizations."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Scale of the fixed, shared initial state vector."
    )

    DEFAULTS = RecurrentDefaults(
        minimum_rate=1 / 49,
        jitter_factor=1.5,
        rms_epsilon=1e-5,
        initialization_standard_deviation=1.0,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.multi_rate.core import (
            MultiRateRecurrent,
        )

        return MultiRateRecurrent
