from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class CallStackRecurrentConfig(RecurrentLayerConfig):
    """Supervised hard push, keep, pop and stop controls with differentiable frames."""

    max_stack_depth: int = field(
        default=16,
        metadata={
            "help": "Maximum simultaneously suspended frames, excluding the zero sentinel."
        },
    )
    max_stack_elements: int = field(
        default=16_777_216,
        metadata={
            "help": "Maximum elements in the live frame tensor or a default projection matrix."
        },
    )
    pooled_frames_flag: bool = field(
        default=False,
        metadata={
            "help": "Max-pool projected valid sites to save one vector per example and frame."
        },
    )
    controller_config: ConfigBase | None = optional_field(
        "Project a pooled processor output to POP, KEEP, PUSH and STOP logits."
    )
    frame_config: ConfigBase | None = optional_field(
        "Width-preserving projection for the frame saved by a PUSH."
    )
    actuator_config: ConfigBase | None = optional_field(
        "Optional width-preserving projection of a child result passed to the resumed caller. Omit for identity."
    )
    teacher_forcing_probability: float = field(
        default=1.0,
        metadata={
            "help": "Probability in [0,1] of executing a supplied training action at a supervised step."
        },
    )
    action_loss_weight: float = field(
        default=1.0,
        metadata={
            "help": "Nonnegative multiplier on each active step's mean supervised action cross entropy."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.call_stack.core import (
            CallStackRecurrent,
        )

        return CallStackRecurrent
