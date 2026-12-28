from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class LatentProgramRecurrentConfig(RecurrentLayerConfig):
    """Infer a task code from support pairs and apply it to separate queries."""

    step_size: float = field(
        default=0.1,
        metadata={
            "help": "Positive ascent step on the sum of valid support log likelihoods."
        },
    )
    stop_update_gradient_flag: bool = field(
        default=True,
        metadata={
            "help": "Stop the gradient through the ascent direction while retaining the identity path."
        },
    )
    num_classes: int | None = optional_field(
        "Use class labels and a bound task readout. Omit for Gaussian vector regression."
    )
    pair_encoder_config: ConfigBase | None = optional_field(
        "Projection from the concatenated support input and target to one task code. Defaults to a SiLU MLP."
    )
    max_support_pairs: int = field(
        default=64, metadata={"help": "Maximum padded support count per task."}
    )
    max_episode_elements: int = field(
        default=4_194_304,
        metadata={
            "help": "Element limit for the pair projection and episode feature tensors."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.latent_program.core import (
            LatentProgramRecurrent,
        )

        return LatentProgramRecurrent
