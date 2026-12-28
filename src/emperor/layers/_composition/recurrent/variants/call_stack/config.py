from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class CallStackRecurrentConfig(RecurrentLayerConfig):
    max_stack_depth: int | None = optional_field(
        "Maximum simultaneously suspended frames, excluding the zero sentinel."
    )
    max_stack_elements: int | None = optional_field(
        "Maximum elements in the live frame tensor or a default projection matrix."
    )
    pooled_frames_flag: bool | None = optional_field(
        "Max-pool projected valid sites to save one vector per example and frame."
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
    teacher_forcing_probability: float | None = optional_field(
        "Probability in [0,1] of executing a supplied training action at a supervised step."
    )
    action_loss_weight: float | None = optional_field(
        "Nonnegative multiplier on each active step's mean supervised action cross entropy."
    )

    DEFAULTS = RecurrentDefaults(
        max_stack_depth=16,
        max_stack_elements=16_777_216,
        pooled_frames_flag=False,
        teacher_forcing_probability=1.0,
        action_loss_weight=1.0,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.call_stack.core import (
            CallStackRecurrent,
        )

        return CallStackRecurrent
