from dataclasses import dataclass, field

from emperor.config import optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class MultiRateRecurrentConfig(RecurrentLayerConfig):
    """One bounded STRM segment with a width-preserving slow readout."""

    minimum_rate: float = field(
        default=1 / 49,
        metadata={"help": "Smallest nominal feature update rate in (0, 1]."},
    )
    slow_readout_threshold: float | None = optional_field(
        "Read nominal rates up to this cutoff. Defaults to sqrt(minimum_rate)."
    )
    jitter_factor: float = field(
        default=1.5,
        metadata={"help": "Training exponent bound J >= 1. Set 1 for fixed rates."},
    )
    rms_epsilon: float = field(
        default=1e-5,
        metadata={
            "help": "Positive variance offset in both gain-free RMS normalizations."
        },
    )
    initialization_standard_deviation: float = field(
        default=1.0,
        metadata={"help": "Scale of the fixed, shared initial state vector."},
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.multi_rate.core import (
            MultiRateRecurrent,
        )

        return MultiRateRecurrent
