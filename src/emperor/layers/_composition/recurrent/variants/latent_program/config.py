from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class LatentProgramRecurrentConfig(RecurrentLayerConfig):
    step_size: float | None = optional_field(
        "Positive ascent step on the sum of valid support log likelihoods."
    )
    stop_update_gradient_flag: bool | None = optional_field(
        "Stop the gradient through the ascent direction while retaining the identity path."
    )
    num_classes: int | None = optional_field(
        "Use class labels and a bound task readout. Omit for Gaussian vector regression."
    )
    pair_encoder_config: ConfigBase | None = optional_field(
        "Projection from the concatenated support input and target to one task code. Defaults to a SiLU MLP."
    )
    max_support_pairs: int | None = optional_field(
        "Maximum padded support count per task."
    )
    max_episode_elements: int | None = optional_field(
        "Element limit for the pair projection and episode feature tensors."
    )

    DEFAULTS = RecurrentDefaults(
        step_size=0.1,
        stop_update_gradient_flag=True,
        max_support_pairs=64,
        max_episode_elements=4_194_304,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.latent_program.core import (
            LatentProgramRecurrent,
        )

        return LatentProgramRecurrent
