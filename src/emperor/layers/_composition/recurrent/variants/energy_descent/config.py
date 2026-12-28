from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class EnergyDescentRecurrentConfig(RecurrentLayerConfig):
    energy_head_config: ConfigBase | None = optional_field(
        "Shared pointwise projection from D to one scalar. Omit for a SiLU MLP."
    )
    step_size: float | None = optional_field(
        "Positive step along the negative state gradient."
    )
    noise_scale: float | None = optional_field(
        "Gaussian perturbation after per-site RMS normalization."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Gaussian scale for a fresh latent state each forward."
    )
    projection_over_sequence_flag: bool | None = optional_field(
        "Project jointly over all valid sites of each example instead of each site."
    )
    rms_epsilon: float | None = optional_field(
        "Positive offset in both gain-free RMS normalizations."
    )

    DEFAULTS = RecurrentDefaults(
        step_size=0.1,
        noise_scale=0.0,
        initialization_standard_deviation=1.0,
        projection_over_sequence_flag=False,
        rms_epsilon=1e-6,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.energy_descent.core import (
            EnergyDescentRecurrent,
        )

        return EnergyDescentRecurrent
