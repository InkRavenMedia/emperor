from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class EnergyDescentRecurrentConfig(RecurrentLayerConfig):
    """One bounded segment of projected descent on a learned scalar energy."""

    energy_head_config: ConfigBase | None = optional_field(
        "Shared pointwise projection from D to one scalar. Omit for a SiLU MLP."
    )
    step_size: float = field(
        default=0.1,
        metadata={"help": "Positive step along the negative state gradient."},
    )
    noise_scale: float = field(
        default=0.0,
        metadata={"help": "Gaussian perturbation after per-site RMS normalization."},
    )
    initialization_standard_deviation: float = field(
        default=1.0,
        metadata={"help": "Gaussian scale for a fresh latent state each forward."},
    )
    projection_over_sequence_flag: bool = field(
        default=False,
        metadata={
            "help": "Project jointly over all valid sites of each example instead of each site."
        },
    )
    rms_epsilon: float = field(
        default=1e-6,
        metadata={"help": "Positive offset in both gain-free RMS normalizations."},
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.energy_descent.core import (
            EnergyDescentRecurrent,
        )

        return EnergyDescentRecurrent
